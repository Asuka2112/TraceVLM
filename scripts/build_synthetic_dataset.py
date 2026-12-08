"""Extract de-watermarked frames and build unified TraceVLM synthetic manifests."""
from __future__ import annotations
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2

sys.path.insert(0, "src/tracevlm")
from contracts import SYSTEM_PROMPT, build_user_prompt

M5_ROOT = Path("data/raw_m5")
M6_ROOT = Path("data/raw_m6")
OUT_ROOT = Path("data/synthetic")

SAMPLE_INDICES = [0, 4, 8, 12, 16, 20, 24, 28]
SAMPLE_TIMESTAMPS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]


def extract_frames_one(args):
    video_path, out_dir, crop_watermark = args
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(out_dir / f"f{i}.jpg") for i in range(len(SAMPLE_INDICES))]
    if all(os.path.exists(p) for p in paths):
        return paths
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = {}
    idx = 0
    wanted = set(SAMPLE_INDICES)
    max_idx = max(SAMPLE_INDICES)
    while idx <= max_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            if crop_watermark:
                # Physically remove the bottom timestamp bar (y=282..320)
                frame = frame[:282, :, :]
            frames[idx] = frame
        idx += 1
    cap.release()
    if len(frames) != len(SAMPLE_INDICES):
        raise RuntimeError(f"Expected {len(SAMPLE_INDICES)} frames from {video_path}, got {len(frames)}")
    for i, fi in enumerate(SAMPLE_INDICES):
        cv2.imwrite(paths[i], frames[fi], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return paths


def make_cot_target(rec: Dict[str, Any], is_m6: bool = False) -> Tuple[str, Dict[str, Any]]:
    outcome = rec["outcome"]
    domain = rec.get("task_domain", "procedural_task")
    instruction = rec["instruction"]
    entities = list(rec.get("involved_entities") or [])

    if is_m6:
        tgt = rec["m6_target"]
        tax = tgt["taxonomy_v2_category"]
        fft = tgt["first_boundary"]
        ev_list = tgt.get("evidence_intervals") or []
        ev = [round(ev_list[0]["start_seconds"], 3), round(ev_list[0]["end_seconds"], 3)] if ev_list else [0.0, 3.5]
        fd = tgt.get("first_divergence_interval")
        fd_iv = [round(fd["start_seconds"], 3), round(fd["end_seconds"], 3)] if fd else None
        ds = tgt.get("downstream_consequence_interval")
        ds_iv = [round(ds["start_seconds"], 3), round(ds["end_seconds"], 3)] if ds else None
    else:
        tgt = rec["divergence_target"]
        tax = tgt["taxonomy_v2_category"]
        fft = tgt["first_boundary"]
        ev_list = tgt.get("interval_set") or []
        ev = [round(ev_list[0]["start_seconds"], 3), round(ev_list[0]["end_seconds"], 3)] if ev_list else [0.0, 3.5]
        fd = tgt.get("first_divergence_interval")
        fd_iv = [round(fd["start_seconds"], 3), round(fd["end_seconds"], 3)] if fd else None
        ds = tgt.get("downstream_consequence_interval")
        ds_iv = [round(ds["start_seconds"], 3), round(ds["end_seconds"], 3)] if ds else None

    if outcome == "success":
        think = (
            f"Checking the {domain.replace('_', ' ')} procedure against the instruction: '{instruction}'. "
            f"Tracking {', '.join(entities)} across t=0.00s to t=3.50s, all required steps progress in valid order "
            f"without any divergence or violation, reaching completion during [{ev[0]:.2f}s, {ev[1]:.2f}s]."
        )
        explanation = f"Procedure completes successfully with valid completion evidence in [{ev[0]:.2f}s, {ev[1]:.2f}s]."
        gt_obj = {
            "outcome": "success",
            "first_failure_time": None,
            "evidence_interval": ev,
            "taxonomy": "none",
            "involved_entities": entities,
            "explanation": explanation,
        }
    else:
        fft_r = round(float(fft), 3)
        ds_note = (
            f" A more salient downstream consequence appears later in [{ds_iv[0]:.2f}s, {ds_iv[1]:.2f}s], "
            f"which must not be confused with the earliest divergence."
            if ds_iv
            else ""
        )
        think = (
            f"Checking the {domain.replace('_', ' ')} procedure against the instruction: '{instruction}'. "
            f"Tracking {', '.join(entities)} chronologically, the earliest observable instruction-breaking event "
            f"({tax}) occurs at t={fft_r:.3f}s with primary evidence in [{ev[0]:.2f}s, {ev[1]:.2f}s].{ds_note}"
        )
        explanation = (
            f"First failure ({tax}) occurs at t={fft_r:.3f}s with evidence in [{ev[0]:.2f}s, {ev[1]:.2f}s], "
            f"preceding any later downstream consequence."
        )
        gt_obj = {
            "outcome": "failure",
            "first_failure_time": fft_r,
            "evidence_interval": ev,
            "taxonomy": tax,
            "involved_entities": entities,
            "explanation": explanation,
        }

    assistant_text = f"<think>\n{think}\n</think>\n```json\n{json.dumps(gt_obj, ensure_ascii=False)}\n```"
    gt_meta = {
        "outcome": outcome,
        "first_failure_time": gt_obj["first_failure_time"],
        "evidence_interval": gt_obj["evidence_interval"],
        "first_divergence_interval": fd_iv,
        "downstream_consequence_interval": ds_iv,
        "taxonomy": tax,
        "involved_entities": entities,
        "duration": float(rec.get("duration_seconds", 4.0)),
        "is_real": False,
        "task_domain": domain,
    }
    return assistant_text, gt_meta


def process_manifest(name: str, root: Path, is_m6: bool, crop_watermark: bool, split_filter=None):
    with open(root / "manifest.json") as f:
        manifest = json.load(f)
    recs = manifest["records"]
    if split_filter is not None:
        recs = [r for r in recs if r["split"] == split_filter]
    tag = "dewm" if crop_watermark else "wm"
    frame_base = OUT_ROOT / f"frames_{name}_{tag}"

    tasks = []
    for r in recs:
        vp = root / r["video_path_t2"]
        od = frame_base / r["sample_id"]
        tasks.append((vp, od, crop_watermark))

    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        all_paths = list(ex.map(extract_frames_one, tasks))

    by_split: Dict[str, List[Dict[str, Any]]] = {}
    for r, fpaths in zip(recs, all_paths):
        assistant_text, gt_meta = make_cot_target(r, is_m6=is_m6)
        user_prompt = build_user_prompt(
            instruction=r["instruction"],
            timestamps=SAMPLE_TIMESTAMPS,
            duration=float(r.get("duration_seconds", 4.0)),
            domain_hint=r.get("task_domain", "procedural video").replace("_", " "),
            candidate_entities=None,
        )
        row = {
            "sample_id": r["sample_id"],
            "source": f"{name}_{tag}",
            "split": r["split"],
            "perturbation": r.get("perturbation", "none"),
            "pair_id": r.get("pair_id"),
            "images": fpaths,
            "timestamps": SAMPLE_TIMESTAMPS,
            "instruction": r["instruction"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_text},
            ],
            "gt": gt_meta,
        }
        by_split.setdefault(r["split"], []).append(row)

    for sp, rows in by_split.items():
        out_file = OUT_ROOT / f"{name}_{sp}_{tag}.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {out_file} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    process_manifest("m5", M5_ROOT, is_m6=False, crop_watermark=True)
    process_manifest("m6", M6_ROOT, is_m6=True, crop_watermark=True)
    process_manifest("m6", M6_ROOT, is_m6=True, crop_watermark=False, split_filter="holdout")
