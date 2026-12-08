"""4-GPU PyTorch DDP Multimodal GRPO (RLVR) Trainer with Domain Randomization for TraceVLM."""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from peft import LoraConfig, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, "src/tracevlm")
from contracts import compute_verifiable_reward


def domain_randomize_frames(imgs: List[Image.Image], rng: random.Random) -> List[Image.Image]:
    b_fac = rng.uniform(0.60, 1.40)
    c_fac = rng.uniform(0.65, 1.45)
    s_fac = rng.uniform(0.45, 1.55)
    invert = rng.random() < 0.30
    out = []
    for im in imgs:
        if invert:
            im = ImageOps.invert(im)
        im = ImageEnhance.Brightness(im).enhance(b_fac)
        im = ImageEnhance.Contrast(im).enhance(c_fac)
        im = ImageEnhance.Color(im).enhance(s_fac)
        out.append(im)
    return out


def build_prompt_inputs(processor, row: Dict[str, Any], device, rng: random.Random, do_aug: bool = True):
    imgs = [Image.open(p).convert("RGB") for p in row["images"]]
    is_synth = ("frames_m5" in row["images"][0])
    if do_aug and is_synth and rng.random() < 0.80:
        imgs = domain_randomize_frames(imgs, rng)
    sys_text = row["messages"][0]["content"]
    user_text = row["messages"][1]["content"]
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
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=imgs, return_tensors="pt", padding=True)
    return {k: v.to(device) for k, v in inputs.items()}


def completion_token_logprobs(model_fn, full_inputs: Dict[str, torch.Tensor], prompt_len: int) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model_fn(**full_inputs)
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    target_ids = full_inputs["input_ids"][:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return tok_lp.squeeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Merged Light-SFT checkpoint")
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_steps", type=int, default=65)
    parser.add_argument("--grad_accum", type=int, default=2, help="Prompts per GPU per opt step")
    parser.add_argument("--group_size", type=int, default=4, help="G rollouts per prompt")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--beta", type=float, default=0.025)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--max_pixels", type=int, default=150528)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rng = random.Random(args.seed + rank * 1009)
    torch.manual_seed(args.seed + rank * 1009)
    torch.cuda.manual_seed_all(args.seed + rank * 1009)

    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels, trust_remote_code=True
    )
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id

    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in base_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "linear_fc1", "linear_fc2"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    if rank == 0:
        peft_model.print_trainable_parameters()

    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False)

    rows = [json.loads(line) for line in open(args.train_data) if line.strip()]
    shuf_rng = random.Random(args.seed)
    shuf_rng.shuffle(rows)
    my_rows = rows[rank::world_size]

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95),
    )
    warmup_steps = max(4, int(0.08 * args.max_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, args.max_steps)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Starting 4-GPU Domain-Randomized Multimodal GRPO: max_steps={args.max_steps}, G={args.group_size}, "
            f"prompts/step={world_size*args.grad_accum} ({world_size*args.grad_accum*args.group_size} rollouts/step)",
            flush=True,
        )

    t_start = time.time()
    row_ptr = 0

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_stats = {
            "total": 0.0, "r_format": 0.0, "r_outcome": 0.0,
            "r_temporal": 0.0, "r_anti_downstream": 0.0, "r_grounding": 0.0,
            "real_r": 0.0, "real_n": 0.0, "synth_r": 0.0, "synth_n": 0.0,
            "nz_adv": 0.0, "kl": 0.0, "resp_len": 0.0, "n_prompts": 0.0, "n_comp": 0.0,
        }

        for acc_idx in range(args.grad_accum):
            row = my_rows[row_ptr % len(my_rows)]
            row_ptr += 1
            gt = json.loads(row["gt_json"]) if "gt_json" in row else row["gt"]
            is_real = bool(gt.get("is_real", False))

            prompt_inputs = build_prompt_inputs(processor, row, device, rng, do_aug=True)
            prompt_len = prompt_inputs["input_ids"].shape[1]

            # 1) Batched G rollouts
            model.module.eval()
            model.module.config.use_cache = True
            with torch.inference_mode():
                gen_out = model.module.generate(
                    **prompt_inputs,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    num_return_sequences=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )

            comp_ids_list = []
            comp_texts = []
            for g in range(args.group_size):
                seq = gen_out[g, prompt_len:].tolist()
                if eos_id in seq:
                    seq = seq[: seq.index(eos_id) + 1]
                while seq and seq[-1] == pad_id:
                    seq.pop()
                if not seq:
                    seq = [eos_id]
                comp_ids_list.append(torch.tensor(seq, dtype=torch.long, device=device))
                comp_texts.append(processor.decode(seq, skip_special_tokens=True).strip())

            # 2) Verifiable rewards & group-normalized advantages
            rew_dicts = [compute_verifiable_reward(txt, gt) for txt in comp_texts]
            totals = [d["total"] for d in rew_dicts]
            mean_r = sum(totals) / len(totals)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in totals) / len(totals))
            nz_adv = 1.0 if std_r > 1e-4 else 0.0
            advs = [(x - mean_r) / (std_r + 1e-4) if std_r > 1e-4 else 0.0 for x in totals]

            step_stats["n_prompts"] += 1.0
            step_stats["nz_adv"] += nz_adv
            for d, cids in zip(rew_dicts, comp_ids_list):
                for k in ("total", "r_format", "r_outcome", "r_temporal", "r_anti_downstream", "r_grounding"):
                    step_stats[k] += d[k]
                if is_real:
                    step_stats["real_r"] += d["total"]
                    step_stats["real_n"] += 1.0
                else:
                    step_stats["synth_r"] += d["total"]
                    step_stats["synth_n"] += 1.0
                step_stats["resp_len"] += float(len(cids))
                step_stats["n_comp"] += 1.0

            # 3) On-policy GRPO update with adapter-disabled reference KL
            model.module.train()
            model.module.config.use_cache = False
            denom = args.grad_accum * args.group_size
            for g_idx, (cids, adv) in enumerate(zip(comp_ids_list, advs)):
                is_last_micro = (acc_idx == args.grad_accum - 1) and (g_idx == args.group_size - 1)
                full_ids = torch.cat([prompt_inputs["input_ids"], cids.unsqueeze(0)], dim=1)
                full_inputs = dict(prompt_inputs)
                full_inputs["input_ids"] = full_ids
                full_inputs["attention_mask"] = torch.ones_like(full_ids)

                with torch.no_grad():
                    with model.module.disable_adapter():
                        ref_lp = completion_token_logprobs(model.module, full_inputs, prompt_len)

                sync_ctx = torch.enable_grad() if is_last_micro else model.no_sync()
                with sync_ctx:
                    cur_lp = completion_token_logprobs(model, full_inputs, prompt_len)
                    old_lp = cur_lp.detach()
                    ratio = torch.exp(cur_lp - old_lp)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    log_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                    kl_per_tok = torch.exp(log_diff) - log_diff - 1.0
                    loss_g = -(torch.minimum(surr1, surr2) - args.beta * kl_per_tok).mean() / denom
                    loss_g.backward()

                step_stats["kl"] += float(kl_per_tok.mean().item())

            del prompt_inputs, gen_out
            torch.cuda.empty_cache()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        keys = [
            "total", "r_format", "r_outcome", "r_temporal", "r_anti_downstream", "r_grounding",
            "real_r", "real_n", "synth_r", "synth_n", "kl", "resp_len", "nz_adv", "n_prompts", "n_comp",
        ]
        vec = torch.tensor([step_stats[k] for k in keys], device=device)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        v = {k: vec[i].item() for i, k in enumerate(keys)}
        nc = max(1.0, v["n_comp"])
        np_ = max(1.0, v["n_prompts"])

        if rank == 0:
            rec = {
                "step": step,
                "rollouts_cum": int(step * world_size * args.grad_accum * args.group_size),
                "total_reward": round(v["total"] / nc, 4),
                "real_reward": round(v["real_r"] / max(1.0, v["real_n"]), 4) if v["real_n"] > 0 else None,
                "synth_reward": round(v["synth_r"] / max(1.0, v["synth_n"]), 4) if v["synth_n"] > 0 else None,
                "r_format": round(v["r_format"] / nc, 4),
                "r_outcome": round(v["r_outcome"] / nc, 4),
                "r_temporal": round(v["r_temporal"] / nc, 4),
                "r_anti_downstream": round(v["r_anti_downstream"] / nc, 4),
                "r_grounding": round(v["r_grounding"] / nc, 4),
                "non_zero_adv_ratio": round(v["nz_adv"] / np_, 4),
                "mean_kl": round(v["kl"] / nc, 5),
                "mean_resp_len": round(v["resp_len"] / nc, 1),
                "grad_norm": round(float(grad_norm), 4),
                "lr": round(scheduler.get_last_lr()[0], 7),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            with open(out_dir / "grpo_history.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if step % 5 == 0 or step == 1 or step == args.max_steps:
                print(json.dumps(rec), flush=True)
            if step % 20 == 0 or step == args.max_steps:
                ckpt_dir = out_dir / f"checkpoint-{step}"
                model.module.save_pretrained(str(ckpt_dir))
                processor.save_pretrained(str(ckpt_dir))
        dist.barrier()

    if rank == 0:
        model.module.save_pretrained(str(out_dir / "final_adapter"))
        processor.save_pretrained(str(out_dir / "final_adapter"))
        print(f"GRPO COMPLETE! Saved -> {out_dir / 'final_adapter'}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
