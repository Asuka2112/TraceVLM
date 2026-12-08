"""4-GPU PyTorch DDP Unified CoT SFT Cold-Start Trainer for TraceVLM (Qwen3-VL)."""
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
from PIL import Image
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup


class TraceVLMSFTDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows = [json.loads(line) for line in open(jsonl_path) if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def build_multimodal_sample(processor, row: Dict[str, Any], assistant_marker_ids: List[int], max_length: int = 3584):
    imgs = [Image.open(p).convert("RGB") for p in row["images"]]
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
    batch = processor(
        text=[full_text],
        images=imgs,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_ids = batch["input_ids"][0]
    labels = input_ids.clone()

    # Find last occurrence of "<|im_start|>assistant\n" and mask everything up to & including it
    ids_list = input_ids.tolist()
    mlen = len(assistant_marker_ids)
    start_pos = -1
    for pos in range(len(ids_list) - mlen, -1, -1):
        if ids_list[pos : pos + mlen] == assistant_marker_ids:
            start_pos = pos + mlen
            break
    if start_pos <= 0:
        raise RuntimeError("Could not locate assistant marker in tokenized sequence")
    labels[:start_pos] = -100
    batch["labels"] = labels.unsqueeze(0)
    return batch


@torch.no_grad()
def evaluate_dev(model, val_loader, processor, assistant_marker_ids, device, rank, world_size):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    for row in val_loader:
        batch = build_multimodal_sample(processor, row[0], assistant_marker_ids)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        logits = out.logits[:, :-1, :]
        labels = batch["labels"][:, 1:]
        mask = labels != -100
        n_tok = int(mask.sum().item())
        if n_tok > 0:
            total_loss += float(out.loss.item()) * n_tok
            preds = logits.argmax(dim=-1)
            total_correct += int(((preds == labels) & mask).sum().item())
            total_tokens += n_tok

    stats = torch.tensor([total_loss, float(total_correct), float(total_tokens)], device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    avg_loss = stats[0].item() / max(1.0, stats[2].item())
    tok_acc = stats[1].item() / max(1.0, stats[2].item())
    model.train()
    return avg_loss, tok_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--val_data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--merged_dir", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--max_pixels", type=int, default=150528)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=64 * 28 * 28,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
    )
    assistant_marker_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze vision encoder backbone; apply LoRA to LLM all-linear + multimodal merger projections
    for name, p in base_model.named_parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "linear_fc1", "linear_fc2"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    if rank == 0:
        peft_model.print_trainable_parameters()

    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False)

    train_ds = TraceVLMSFTDataset(args.train_data)
    val_ds = TraceVLMSFTDataset(args.val_data)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, collate_fn=lambda x: x)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, collate_fn=lambda x: x)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(5, int(0.05 * total_opt_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting 4-GPU DDP SFT: {len(train_ds)} train, {len(val_ds)} val, {args.epochs} epochs, {total_opt_steps} opt steps", flush=True)

    history = []
    opt_step = 0
    t_start = time.time()
    best_val_loss = 1e9

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        running_loss = 0.0
        running_tok_acc = 0.0
        running_n = 0

        for micro_step, row_list in enumerate(train_loader, 1):
            batch = build_multimodal_sample(processor, row_list[0], assistant_marker_ids)
            batch = {k: v.to(device) for k, v in batch.items()}
            sync_now = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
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
                    acc = float(((logits.argmax(dim=-1) == labels) & mask).sum().item()) / n_tok
                    running_loss += float(out.loss.item())
                    running_tok_acc += acc
                    running_n += 1

            if sync_now:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 15 == 0 or opt_step == total_opt_steps:
                    t_vec = torch.tensor([running_loss, running_tok_acc, float(running_n)], device=device)
                    dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
                    avg_l = t_vec[0].item() / max(1.0, t_vec[2].item())
                    avg_a = t_vec[1].item() / max(1.0, t_vec[2].item())
                    running_loss = running_tok_acc = 0.0
                    running_n = 0
                    if rank == 0:
                        el = time.time() - t_start
                        rec = {
                            "step": opt_step,
                            "epoch": round(epoch + micro_step / len(train_loader), 3),
                            "train_loss": round(avg_l, 5),
                            "train_tok_acc": round(avg_a, 4),
                            "lr": round(scheduler.get_last_lr()[0], 7),
                            "grad_norm": round(float(grad_norm), 4),
                            "elapsed_s": round(el, 1),
                        }
                        history.append(rec)
                        print(json.dumps(rec), flush=True)

        # End-of-epoch validation
        val_loss, val_acc = evaluate_dev(model, val_loader, processor, assistant_marker_ids, device, rank, world_size)
        if rank == 0:
            vrec = {"event": "epoch_eval", "epoch": epoch + 1, "step": opt_step, "val_loss": round(val_loss, 5), "val_tok_acc": round(val_acc, 4)}
            history.append(vrec)
            print(json.dumps(vrec), flush=True)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.module.save_pretrained(str(out_dir / "best_adapter"))
                processor.save_pretrained(str(out_dir / "best_adapter"))
        dist.barrier()

    if rank == 0:
        model.module.save_pretrained(str(out_dir / "last_adapter"))
        with open(out_dir / "sft_history.json", "w") as f:
            json.dump(history, f, indent=2)
        print("Merging best LoRA adapter into standalone SFT checkpoint for GRPO...", flush=True)
        # Reload clean base on CPU/GPU0 and merge best_adapter
        from peft import PeftModel
        del model, peft_model, base_model
        torch.cuda.empty_cache()
        clean_base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True)
        merged = PeftModel.from_pretrained(clean_base, str(out_dir / "best_adapter")).merge_and_unload()
        Path(args.merged_dir).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merged_dir)
        processor.save_pretrained(args.merged_dir)
        print(f"SFT COMPLETE! Best val_loss={best_val_loss:.5f} | Merged saved -> {args.merged_dir}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
