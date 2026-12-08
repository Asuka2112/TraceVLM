"""4-GPU DDP Light SFT Cold-Start with Visual Domain Randomization (prevents cross-domain SFT memorization)."""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
from PIL import Image, ImageEnhance, ImageOps
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup


def domain_randomize_frames(imgs: List[Image.Image], rng: random.Random) -> List[Image.Image]:
    """Consistent video-level photometric jitter to break synthetic color/background memorization."""
    b_fac = rng.uniform(0.65, 1.35)
    c_fac = rng.uniform(0.65, 1.45)
    s_fac = rng.uniform(0.5, 1.5)
    invert = rng.random() < 0.25
    out = []
    for im in imgs:
        if invert:
            im = ImageOps.invert(im)
        im = ImageEnhance.Brightness(im).enhance(b_fac)
        im = ImageEnhance.Contrast(im).enhance(c_fac)
        im = ImageEnhance.Color(im).enhance(s_fac)
        out.append(im)
    return out


class TraceVLMSFTDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = [json.loads(line) for line in open(jsonl_path) if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def build_multimodal_sample(processor, row: Dict[str, Any], assistant_marker_ids: List[int], rng: random.Random, do_aug: bool = True, max_length: int = 3584):
    imgs = [Image.open(p).convert("RGB") for p in row["images"]]
    is_synth = ("frames_m5" in row["images"][0])
    if do_aug and is_synth and rng.random() < 0.75:
        imgs = domain_randomize_frames(imgs, rng)

    sys_text = row["messages"][0]["content"]
    user_text = row["messages"][1]["content"]
    asst_text = row["messages"][2]["content"]

    parts = user_text.split("<image>")
    user_content = []
    for idx, part in enumerate(parts):
        if part:
            user_content.append({"type": "text", "text": part})
        if idx < len(imgs):
            user_content.append({"type": "image", "image": imgs[idx]})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": asst_text}]},
    ]
    full_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    batch = processor(text=[full_text], images=imgs, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = batch["input_ids"][0]
    labels = input_ids.clone()
    ids_list = input_ids.tolist()
    mlen = len(assistant_marker_ids)
    start_pos = -1
    for pos in range(len(ids_list) - mlen, -1, -1):
        if ids_list[pos : pos + mlen] == assistant_marker_ids:
            start_pos = pos + mlen
            break
    if start_pos <= 0:
        raise RuntimeError("Could not locate assistant marker")
    labels[:start_pos] = -100
    batch["labels"] = labels.unsqueeze(0)
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--max_pixels", type=int, default=150528)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rng = random.Random(args.seed + rank * 131)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    processor = AutoProcessor.from_pretrained(args.model, min_pixels=64*28*28, max_pixels=args.max_pixels, trust_remote_code=True)
    assistant_marker_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in base_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "linear_fc1", "linear_fc2"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False)

    train_ds = TraceVLMSFTDataset(args.train_data)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, collate_fn=lambda x: x)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup_steps = max(4, int(0.1 * args.max_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, args.max_steps)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting Light SFT Cold-Start (Domain-Randomized): max_steps={args.max_steps}, lr={args.lr}, r={args.lora_rank}", flush=True)

    opt_step = 0
    t0 = time.time()
    running_loss = running_acc = 0.0
    running_n = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for micro_step, row_list in enumerate(train_loader, 1):
        batch = build_multimodal_sample(processor, row_list[0], assistant_marker_ids, rng, do_aug=True)
        batch = {k: v.to(device) for k, v in batch.items()}
        sync_now = (micro_step % args.grad_accum == 0)
        ctx = model.no_sync() if not sync_now else torch.enable_grad()
        with ctx:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()

        with torch.no_grad():
            logits = out.logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            mask = labels != -100
            n_tok = int(mask.sum().item())
            if n_tok > 0:
                running_loss += float(out.loss.item())
                running_acc += float(((logits.argmax(dim=-1) == labels) & mask).sum().item()) / n_tok
                running_n += 1

        if sync_now:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % 15 == 0 or opt_step == args.max_steps:
                vec = torch.tensor([running_loss, running_acc, float(running_n)], device=device)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                if rank == 0:
                    print(json.dumps({
                        "step": opt_step,
                        "train_loss": round(vec[0].item() / max(1.0, vec[2].item()), 5),
                        "train_tok_acc": round(vec[1].item() / max(1.0, vec[2].item()), 4),
                        "lr": round(scheduler.get_last_lr()[0], 7),
                        "grad_norm": round(float(grad_norm), 4),
                        "elapsed_s": round(time.time() - t0, 1),
                    }), flush=True)
                running_loss = running_acc = running_n = 0.0
            if opt_step >= args.max_steps:
                break

    if rank == 0:
        model.module.save_pretrained(str(out_dir / "adapter"))
        processor.save_pretrained(str(out_dir / "adapter"))
        print(f"Light SFT Cold-Start saved -> {out_dir / 'adapter'}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
