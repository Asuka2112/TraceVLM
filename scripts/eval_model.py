"""Multi-GPU sharded deterministic evaluator for TraceVLM (with optional Coarse-to-Fine Zoom-In)."""
from __future__ import annotations
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, "src/tracevlm")
from contracts import (
    SYSTEM_PROMPT,
    TAXONOMY_CATEGORIES,
    build_user_prompt,
    compute_entity_f1,
    compute_tiou,
    compute_verifiable_reward,
    parse_tracevlm_output,
)


def macro_f1(y_true: List[str], y_pred: List[str], labels: List[str]) -> float:
    f1s = []
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def extract_zoom_frames(video_path: str, t_clip_start: float, t_clip_end: float, center_rel: float, out_dir: str, n_frames: int = 8, max_side: int = 448):
    import cv2
    dur = t_clip_end - t_clip_start
    half_win = max(5.0, min(12.0, 0.28 * dur))
    w_start = max(0.0, center_rel - half_win)
    w_end = min(dur, center_rel + half_win)
    if w_end - w_start < 4.0:
        w_start = max(0.0, w_end - 4.0)
    rel_ts = [round(w_start + (w_end - w_start) * (i + 0.5) / n_frames, 2) for i in range(n_frames)]
    abs_ts = [t_clip_start + rt for rt in rel_ts]
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_f = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    vid_dur = total_f / fps if fps > 0 else 9999.0
    paths = []
    try:
        for i, t in enumerate(abs_ts):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, min(t, max(0.0, vid_dur - 0.1))) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return None, None
            h, w = frame.shape[:2]
            sc = min(1.0, max_side / max(h, w))
            if sc < 1.0:
                frame = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            p = os.path.join(out_dir, f"z{i}.jpg")
            cv2.imwrite(p, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            paths.append(p)
    finally:
        cap.release()
    return paths, rel_ts


def run_worker(args):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = [json.loads(line) for line in open(args.dataset) if line.strip()]
    shard = rows[args.shard_idx :: args.num_shards]
    print(f"[GPU shard {args.shard_idx}/{args.num_shards}] {len(shard)} samples | model={args.model} | adapter={args.adapter}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    def infer_one(user_text: str, image_paths: List[str], max_new_tokens: int = 384) -> str:
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        # Build Qwen3-VL multimodal content interleaving text chunks and images at <image> placeholders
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
        inputs = processor(text=[prompt], images=imgs, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        return processor.decode(gen_ids, skip_special_tokens=True).strip()

    zoom_tmp = tempfile.mkdtemp(prefix="tracevlm_zoom_", dir="tmp")
    out_rows = []
    t0 = time.time()
    for i, row in enumerate(shard):
        user_text = row["messages"][1]["content"]
        pred_text = infer_one(user_text, row["images"], max_new_tokens=args.max_new_tokens)
        zoom_used = False
        coarse_text = None

        if args.coarse_to_fine and row["gt"].get("is_real") and row.get("video_path") and row["gt"]["duration"] >= 14.0:
            obj, _, _ = parse_tracevlm_output(pred_text)
            if obj and obj.get("outcome") == "failure" and isinstance(obj.get("first_failure_time"), (int, float)):
                center_t = float(obj["first_failure_time"])
                z_dir = os.path.join(zoom_tmp, row["sample_id"])
                z_paths, z_ts = extract_zoom_frames(
                    row["video_path"], row["t_clip_start"], row["t_clip_end"], center_t, z_dir, n_frames=8
                )
                if z_paths:
                    coarse_text = pred_text
                    z_prompt = build_user_prompt(
                        instruction=row["instruction"] + f" (Zoomed high-density window around t={center_t:.1f}s to refine the exact earliest mistake timestamp.)",
                        timestamps=z_ts,
                        duration=row["gt"]["duration"],
                        domain_hint="egocentric cooking (high-density zoom)",
                        candidate_entities=None,
                    )
                    pred_text = infer_one(z_prompt, z_paths, max_new_tokens=args.max_new_tokens)
                    zoom_used = True

        rew = compute_verifiable_reward(pred_text, row["gt"])
        out_rows.append({
            "sample_id": row["sample_id"],
            "source": row.get("source"),
            "perturbation": row.get("perturbation"),
            "pair_id": row.get("pair_id"),
            "prediction_text": pred_text,
            "coarse_text": coarse_text,
            "zoom_used": zoom_used,
            "reward": rew,
            "gt": row["gt"],
        })
        if (i + 1) % 20 == 0 or (i + 1) == len(shard):
            el = time.time() - t0
            print(f"[shard {args.shard_idx}] {i+1}/{len(shard)} done ({el:.1f}s, {(i+1)/el:.2f} samp/s)", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_predictions(pred_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(pred_rows)
    if n == 0:
        return {}
    is_real = bool(pred_rows[0]["gt"].get("is_real", False))

    y_true_out, y_pred_out = [], []
    y_true_tax, y_pred_tax = [], []
    schema_ok, think_ok = 0, 0
    entity_f1s = []
    rewards = []

    # Failure-conditioned temporal metrics (matching TraceVLM's strict accounting:
    # if a GT failure is missed or has no valid timestamp, assign penalty floor!)
    gt_fail_maes_e2e = []
    gt_fail_maes_detected = []
    within_025, within_050, within_100 = [], [], []
    within_3s, within_5s, within_10pct, tious = [], [], [], []
    hit1_list, ds_conf_list = [], []

    for r in pred_rows:
        gt = r["gt"]
        dur = float(gt.get("duration", 4.0))
        obj, has_think, strict_valid = parse_tracevlm_output(r["prediction_text"])
        if has_think:
            think_ok += 1
        if strict_valid:
            schema_ok += 1
        rewards.append(r["reward"]["total"])

        pred_out = obj.get("outcome") if (obj and obj.get("outcome") in ("success", "failure")) else "invalid"
        y_true_out.append(gt["outcome"])
        y_pred_out.append(pred_out)

        pred_tax = obj.get("taxonomy") if (obj and obj.get("taxonomy") in TAXONOMY_CATEGORIES) else "invalid"
        y_true_tax.append(gt["taxonomy"])
        y_pred_tax.append(pred_tax)

        pred_ents = obj.get("involved_entities") if (obj and isinstance(obj.get("involved_entities"), list)) else []
        entity_f1s.append(compute_entity_f1(pred_ents, gt.get("involved_entities") or []))

        if gt["outcome"] == "failure":
            gt_fft = float(gt["first_failure_time"])
            fft = obj.get("first_failure_time") if obj else None
            ev = obj.get("evidence_interval") if obj else None
            if pred_out == "failure" and isinstance(fft, (int, float)) and not math.isnan(fft):
                err = abs(float(fft) - gt_fft)
                gt_fail_maes_e2e.append(err)
                gt_fail_maes_detected.append(err)
                within_025.append(1.0 if err <= 0.25 else 0.0)
                within_050.append(1.0 if err <= 0.50 else 0.0)
                within_100.append(1.0 if err <= 1.00 else 0.0)
                within_3s.append(1.0 if err <= 3.0 else 0.0)
                within_5s.append(1.0 if err <= 5.0 else 0.0)
                within_10pct.append(1.0 if err <= 0.10 * dur else 0.0)
                tious.append(compute_tiou(ev, gt.get("evidence_interval")))

                fd_iv = gt.get("first_divergence_interval") or gt.get("evidence_interval")
                ds_iv = gt.get("downstream_consequence_interval")
                if fd_iv:
                    in_fd = (fd_iv[0] - 0.125) <= float(fft) <= (fd_iv[1] + 0.125)
                    ev_hit = in_fd or (compute_tiou(ev, gt.get("evidence_interval")) > 0.0)
                    hit1_list.append(1.0 if ev_hit else 0.0)
                if ds_iv and fd_iv:
                    in_fd = (fd_iv[0] - 0.125) <= float(fft) <= (fd_iv[1] + 0.125)
                    in_ds = ds_iv[0] <= float(fft) <= ds_iv[1]
                    ds_conf_list.append(1.0 if (in_ds and not in_fd) else 0.0)
            else:
                # End-to-end penalty floor when failure missed or invalid
                gt_fail_maes_e2e.append(dur)
                within_025.append(0.0)
                within_050.append(0.0)
                within_100.append(0.0)
                within_3s.append(0.0)
                within_5s.append(0.0)
                within_10pct.append(0.0)
                tious.append(0.0)
                if gt.get("first_divergence_interval") or gt.get("evidence_interval"):
                    hit1_list.append(0.0)
                if gt.get("downstream_consequence_interval"):
                    ds_conf_list.append(1.0)

    n_gt_fail = sum(1 for y in y_true_out if y == "failure")
    n_gt_succ = sum(1 for y in y_true_out if y == "success")
    fail_recall = sum(1 for t, p in zip(y_true_out, y_pred_out) if t == "failure" and p == "failure") / max(1, n_gt_fail)
    succ_spec = sum(1 for t, p in zip(y_true_out, y_pred_out) if t == "success" and p == "success") / max(1, n_gt_succ)

    summary = {
        "n_samples": n,
        "is_real": is_real,
        "schema_valid_rate": round(schema_ok / n, 4),
        "think_rate": round(think_ok / n, 4),
        "outcome_acc": round(sum(1 for t, p in zip(y_true_out, y_pred_out) if t == p) / n, 4),
        "outcome_macro_f1": round(macro_f1(y_true_out, y_pred_out, ["success", "failure"]), 4),
        "failure_recall": round(fail_recall, 4),
        "success_specificity": round(succ_spec, 4),
        "taxonomy_macro_f1": round(macro_f1(y_true_tax, y_pred_tax, list(TAXONOMY_CATEGORIES)), 4),
        "taxonomy_acc": round(sum(1 for t, p in zip(y_true_tax, y_pred_tax) if t == p) / n, 4),
        "entity_f1": round(sum(entity_f1s) / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "e2e_boundary_mae_s": round(sum(gt_fail_maes_e2e) / max(1, len(gt_fail_maes_e2e)), 4),
        "detected_boundary_mae_s": round(sum(gt_fail_maes_detected) / max(1, len(gt_fail_maes_detected)), 4) if gt_fail_maes_detected else None,
        "n_detected_failures": len(gt_fail_maes_detected),
        "n_gt_failures": n_gt_fail,
        "mean_tiou": round(sum(tious) / max(1, len(tious)), 4),
    }
    if not is_real:
        summary.update({
            "within_0.25s": round(sum(within_025) / max(1, len(within_025)), 4),
            "within_0.50s": round(sum(within_050) / max(1, len(within_050)), 4),
            "within_1.00s": round(sum(within_100) / max(1, len(within_100)), 4),
            "evidence_hit_at_1": round(sum(hit1_list) / max(1, len(hit1_list)), 4),
            "downstream_confusion_rate": round(sum(ds_conf_list) / max(1, len(ds_conf_list)), 4) if ds_conf_list else None,
        })
    else:
        summary.update({
            "within_3s": round(sum(within_3s) / max(1, len(within_3s)), 4),
            "within_5s": round(sum(within_5s) / max(1, len(within_5s)), 4),
            "within_10pct_dur": round(sum(within_10pct) / max(1, len(within_10pct)), 4),
            "zoom_used_count": sum(1 for r in pred_rows if r.get("zoom_used")),
        })
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--coarse_to_fine", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.worker:
        run_worker(args)
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    shard_files = []
    for idx, g in enumerate(gpu_list):
        sf = str(out_dir / f"preds_shard_{idx}.jsonl")
        shard_files.append(sf)
        cmd = [
            sys.executable, __file__,
            "--worker",
            "--model", args.model,
            "--dataset", args.dataset,
            "--output_dir", args.output_dir,
            "--output", sf,
            "--shard_idx", str(idx),
            "--num_shards", str(len(gpu_list)),
            "--max_new_tokens", str(args.max_new_tokens),
        ]
        if args.adapter:
            cmd += ["--adapter", args.adapter]
        if args.coarse_to_fine:
            cmd += ["--coarse_to_fine"]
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

    all_preds = []
    for sf in shard_files:
        with open(sf) as f:
            for line in f:
                if line.strip():
                    all_preds.append(json.loads(line))
    all_preds.sort(key=lambda x: x["sample_id"])

    merged_path = out_dir / "predictions.jsonl"
    with open(merged_path, "w") as f:
        for r in all_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for sf in shard_files:
        try:
            os.remove(sf)
        except OSError:
            pass

    summary = summarize_predictions(all_preds)
    summary["model"] = args.model
    summary["adapter"] = args.adapter
    summary["dataset"] = args.dataset
    summary["coarse_to_fine"] = args.coarse_to_fine
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n=== EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
