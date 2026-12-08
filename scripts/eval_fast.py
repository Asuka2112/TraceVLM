"""Fast batched multi-GPU evaluator supporting multiple datasets per load + Coarse-to-Fine Zoom-In."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, "src/tracevlm")
sys.path.insert(0, "scripts")
from contracts import SYSTEM_PROMPT, build_user_prompt, compute_verifiable_reward, parse_tracevlm_output
from eval_model import extract_zoom_frames, summarize_predictions


def run_worker(args):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=64 * 28 * 28,
        max_pixels=args.max_pixels,
        trust_remote_code=True,
    )
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        trust_remote_code=True,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def build_prompt_and_imgs(user_text: str, image_paths: List[str]):
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        parts = user_text.split("<image>")
        content = []
        for idx, part in enumerate(parts):
            if part:
                content.append({"type": "text", "text": part})
            if idx < len(imgs):
                content.append({"type": "image", "image": imgs[idx]})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": content},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt, imgs

    def infer_batch(items: List[tuple], max_new_tokens: int) -> List[str]:
        prompts = []
        all_imgs = []
        for ut, ipaths in items:
            pr, imgs = build_prompt_and_imgs(ut, ipaths)
            prompts.append(pr)
            all_imgs.extend(imgs)
        inputs = processor(text=prompts, images=all_imgs, return_tensors="pt", padding=True).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        res = []
        for b in range(len(items)):
            gen = out_ids[b, in_len:]
            res.append(processor.decode(gen, skip_special_tokens=True).strip())
        return res

    zoom_tmp = tempfile.mkdtemp(prefix="tracevlm_zoom_", dir="tmp")

    for spec in args.datasets:
        # format: tag::dataset_path::out_dir::zoom(0|1)
        tag, ds_path, out_dir, zoom_flag = spec.split("::")
        do_zoom = zoom_flag == "1"
        rows = [json.loads(line) for line in open(ds_path) if line.strip()]
        shard = rows[args.shard_idx :: args.num_shards]
        t0 = time.time()
        print(f"[shard {args.shard_idx}] START {tag} ({len(shard)} samples, bs={args.batch_size}, zoom={do_zoom})", flush=True)

        # Pass 1 batched
        pass1_texts = []
        for s_idx in range(0, len(shard), args.batch_size):
            batch_rows = shard[s_idx : s_idx + args.batch_size]
            items = [(r["messages"][1]["content"], r["images"]) for r in batch_rows]
            pass1_texts.extend(infer_batch(items, args.max_new_tokens))

        # Optional Pass 2 Coarse-to-Fine Zoom-In on detected failures for real long videos
        final_texts = list(pass1_texts)
        coarse_texts = [None] * len(shard)
        zoom_used = [False] * len(shard)
        if do_zoom:
            zoom_jobs = []
            for idx_r, (row, ptxt) in enumerate(zip(shard, pass1_texts)):
                if row["gt"].get("is_real") and row.get("video_path") and row["gt"]["duration"] >= 14.0:
                    obj, _, _ = parse_tracevlm_output(ptxt)
                    if obj and obj.get("outcome") == "failure" and isinstance(obj.get("first_failure_time"), (int, float)):
                        center_t = float(obj["first_failure_time"])
                        z_dir = os.path.join(zoom_tmp, f"{tag}_{row['sample_id']}")
                        z_paths, z_ts = extract_zoom_frames(
                            row["video_path"], row["t_clip_start"], row["t_clip_end"], center_t, z_dir, n_frames=12
                        )
                        if z_paths:
                            z_prompt = build_user_prompt(
                                instruction=row["instruction"] + f" (High-density zoom around t={center_t:.1f}s to refine the exact earliest mistake timestamp.)",
                                timestamps=z_ts,
                                duration=row["gt"]["duration"],
                                domain_hint="egocentric cooking (zoom)",
                                candidate_entities=None,
                            )
                            zoom_jobs.append((idx_r, z_prompt, z_paths, ptxt))
            for s_idx in range(0, len(zoom_jobs), args.batch_size):
                sub = zoom_jobs[s_idx : s_idx + args.batch_size]
                z_out = infer_batch([(x[1], x[2]) for x in sub], args.max_new_tokens)
                for (idx_r, _, _, old_txt), new_txt in zip(sub, z_out):
                    # Keep Pass 2 temporal refinement only if it still parses validly as failure
                    new_obj, _, new_valid = parse_tracevlm_output(new_txt)
                    if new_obj and new_obj.get("outcome") == "failure" and isinstance(new_obj.get("first_failure_time"), (int, float)):
                        coarse_texts[idx_r] = old_txt
                        final_texts[idx_r] = new_txt
                        zoom_used[idx_r] = True

        out_file = Path(out_dir) / f"preds_shard_{args.shard_idx}.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            for row, ptxt, ctxt, zu in zip(shard, final_texts, coarse_texts, zoom_used):
                rew = compute_verifiable_reward(ptxt, row["gt"])
                f.write(json.dumps({
                    "sample_id": row["sample_id"],
                    "source": row.get("source"),
                    "perturbation": row.get("perturbation"),
                    "pair_id": row.get("pair_id"),
                    "prediction_text": ptxt,
                    "coarse_text": ctxt,
                    "zoom_used": zu,
                    "reward": rew,
                    "gt": row["gt"],
                }, ensure_ascii=False) + "\n")
        el = time.time() - t0
        print(f"[shard {args.shard_idx}] DONE {tag}: {len(shard)} in {el:.1f}s ({len(shard)/el:.2f} samp/s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--datasets", nargs="+", required=True, help="tag::dataset_path::out_dir::zoom(0|1)")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--max_pixels", type=int, default=150528)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    procs = []
    for idx, g in enumerate(gpu_list):
        cmd = [
            sys.executable, __file__,
            "--worker",
            "--model", args.model,
            "--datasets", *args.datasets,
            "--batch_size", str(args.batch_size),
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_pixels", str(args.max_pixels),
            "--shard_idx", str(idx),
            "--num_shards", str(len(gpu_list)),
        ]
        if args.adapter:
            cmd += ["--adapter", args.adapter]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = g
        env["TMPDIR"] = "tmp"
        procs.append(subprocess.Popen(cmd, env=env))

    rc = 0
    for p in procs:
        r = p.wait()
        if r != 0:
            rc = r
    if rc != 0:
        raise SystemExit(f"Worker failed with exit code {rc}")

    for spec in args.datasets:
        tag, ds_path, out_dir, zoom_flag = spec.split("::")
        od = Path(out_dir)
        all_preds = []
        for idx in range(len(gpu_list)):
            sf = od / f"preds_shard_{idx}.jsonl"
            with open(sf) as f:
                for line in f:
                    if line.strip():
                        all_preds.append(json.loads(line))
            os.remove(sf)
        all_preds.sort(key=lambda x: x["sample_id"])
        with open(od / "predictions.jsonl", "w") as f:
            for r in all_preds:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = summarize_predictions(all_preds)
        summary["tag"] = tag
        summary["model"] = args.model
        summary["adapter"] = args.adapter
        summary["dataset"] = ds_path
        summary["coarse_to_fine"] = (zoom_flag == "1")
        with open(od / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n=== SUMMARY [{tag}] ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
