"""Build double-shortcut-free, video-disjoint 12-frame Qualcomm Ego-Mistake dataset."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2

sys.path.insert(0, "src/tracevlm")
from contracts import SYSTEM_PROMPT, build_user_prompt

RAW_ROOT = Path("data/qualcomm_raw")
OUT_ROOT = Path("data/qualcomm_clean")

COOKING_ENTITIES = [
    "oven", "stove", "microwave", "burner", "heat", "pan", "pot", "skillet", "tray", "baking tray",
    "bowl", "plate", "cup", "measuring cup", "spoon", "tablespoon", "teaspoon", "whisk", "spatula",
    "knife", "cutting board", "fork", "blender", "mixer", "foil", "parchment paper", "lid", "timer",
    "egg", "eggs", "milk", "sugar", "flour", "butter", "oil", "water", "salt", "pepper", "cheese",
    "bread", "toast", "onion", "tomato", "garlic", "pasta", "noodles", "rice", "chicken", "meat",
    "sauce", "chocolate", "vanilla", "baking powder", "baking soda", "cream", "yogurt", "fruit",
    "banana", "strawberry", "apple", "lemon", "tea", "coffee", "cake", "batter", "dough", "mixture",
    "salad", "lettuce", "carrot", "potato", "cucumber", "avocado", "herb", "spice", "honey", "jam",
    "peanut butter", "oats", "cereal", "tortilla", "wrap", "sandwich", "omelette", "pancake",
]


def extract_entities(text: str) -> List[str]:
    low = text.lower()
    found = []
    for ent in sorted(COOKING_ENTITIES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(ent)}\b", low):
            if not any(ent in prev for prev in found):
                found.append(ent)
    return found[:6] if found else ["cooking utensil", "ingredient"]


def classify_taxonomy(feedback: str) -> str:
    low = feedback.lower()
    if any(k in low for k in ["instead of", "supposed to", "not ", "wrong ", "other ", "different "]):
        if any(k in low for k in ["egg", "two", "three", "one", "half", "quarter", "more", "less", "too much", "too little", "small", "big", "size", "cup", "spoon"]):
            return "visible_wrong_quantity_or_tool"
        return "visible_wrong_entity_or_destination"
    if any(k in low for k in ["too small", "too big", "bigger", "smaller", "more ", "less ", "too much", "enough", "tablespoon", "teaspoon", "cup", "measure", "amount", "quantity"]):
        return "visible_wrong_quantity_or_tool"
    if any(k in low for k in ["wait", "before", "first", "too early", "order", "already", "after"]):
        return "visible_sequence_violation"
    return "visible_noncompletion"


def det_u(key: str, lo: float, hi: float) -> float:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return lo + h * (hi - lo)


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def extract_clip_frames(args):
    video_path, sample_id, abs_timestamps, out_dir, max_side = args
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(out_dir / f"f{i:02d}.jpg") for i in range(len(abs_timestamps))]
    if all(os.path.exists(p) for p in paths):
        return sample_id, paths, None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return sample_id, None, f"cannot open {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    vid_dur = total_frames / fps if fps > 0 else 9999.0
    try:
        for i, t in enumerate(abs_timestamps):
            t_clamped = max(0.0, min(t, max(0.0, vid_dur - 0.1)))
            cap.set(cv2.CAP_PROP_POS_MSEC, t_clamped * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return sample_id, None, f"frame read fail at {t_clamped:.2f}s"
            h, w = frame.shape[:2]
            scale = min(1.0, max_side / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(paths[i], frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    finally:
        cap.release()
    return sample_id, paths, None


def audit_subset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    y = [1 if r["outcome"] == "failure" else 0 for r in rows]
    d = [r["duration"] for r in rows]
    fails = [r for r in rows if r["outcome"] == "failure"]
    succs = [r for r in rows if r["outcome"] == "success"]
    best_tail = min((sum(abs((x["duration"] - c) - x["first_failure_time"]) for x in fails) / len(fails), c) for c in [i * 0.5 for i in range(1, 80)])
    best_ratio = min((sum(abs((x["duration"] * a) - x["first_failure_time"]) for x in fails) / len(fails), a) for a in [i * 0.02 for i in range(5, 48)])
    best_const = min((sum(abs(c - x["first_failure_time"]) for x in fails) / len(fails), c) for c in [i * 0.5 for i in range(1, 80)])
    w3_tail = sum(1 for x in fails if abs((x["duration"] - best_tail[1]) - x["first_failure_time"]) <= 3.0) / len(fails)
    w5_tail = sum(1 for x in fails if abs((x["duration"] - best_tail[1]) - x["first_failure_time"]) <= 5.0) / len(fails)
    w3_ratio = sum(1 for x in fails if abs((x["duration"] * best_ratio[1]) - x["first_failure_time"]) <= 3.0) / len(fails)
    w5_ratio = sum(1 for x in fails if abs((x["duration"] * best_ratio[1]) - x["first_failure_time"]) <= 5.0) / len(fails)
    tails = [x["duration"] - x["first_failure_time"] for x in fails]
    ratios = [x["first_failure_time"] / x["duration"] for x in fails]
    return {
        "total": len(rows),
        "n_failure": len(fails),
        "n_success": len(succs),
        "succ_median_dur_s": round(statistics.median(x["duration"] for x in succs), 2),
        "fail_median_dur_s": round(statistics.median(x["duration"] for x in fails), 2),
        "duration_only_auroc": round(compute_auroc(y, d), 4),
        "tail_range_s": [round(min(tails), 2), round(max(tails), 2)],
        "ratio_range": [round(min(ratios), 3), round(max(ratios), 3)],
        "oracle_blind_tail": {"c_s": best_tail[1], "mae_s": round(best_tail[0], 4), "within_3s": round(w3_tail, 4), "within_5s": round(w5_tail, 4)},
        "oracle_blind_ratio": {"alpha": round(best_ratio[1], 2), "mae_s": round(best_ratio[0], 4), "within_3s": round(w3_ratio, 4), "within_5s": round(w5_ratio, 4)},
        "oracle_blind_const": {"c_s": best_const[1], "mae_s": round(best_const[0], 4)},
    }


def main():
    ann = json.load(open(RAW_ROOT / "annotations/annotations.json"))
    valid_rows = [(r, RAW_ROOT / "videos" / f"{r['video_id']}.MP4") for r in ann if (RAW_ROOT / "videos" / f"{r['video_id']}.MP4").exists()]

    vids = sorted(r["video_id"] for r, _ in valid_rows)
    rng = random.Random(20261207)
    rng.shuffle(vids)
    test_vids = set(vids[:9])
    dev_vids = set(vids[9:13])
    train_vids = set(vids[13:])

    # Collect empirical natural success durations to match failure window lengths (eliminates BOTH duration leak & tail leak!)
    raw_succ_durs = []
    for row, _ in valid_rows:
        types, ts = row["text_types"], row["text_timestamps"]
        insts = [i for i, tp in enumerate(types) if tp == "Instruction"]
        for k, idx in enumerate(insts):
            end_idx = insts[k + 1] if k + 1 < len(insts) else len(types)
            st, sp_ts = types[idx:end_idx], ts[idx:end_idx]
            fbs = [j for j, tp in enumerate(st) if tp == "Feedback"]
            sucs = [j for j, tp in enumerate(st) if tp == "Success"]
            if not fbs and sucs:
                d = min(65.0, float(sp_ts[sucs[-1]]) - float(sp_ts[0]))
                if d >= 8.0:
                    raw_succ_durs.append(d)
    raw_succ_durs.sort()

    raw_steps = []
    for row, vp in valid_rows:
        vid = row["video_id"]
        split = "test" if vid in test_vids else ("dev" if vid in dev_vids else "train")
        texts, types, ts = row["texts"], row["text_types"], row["text_timestamps"]
        insts = [i for i, tp in enumerate(types) if tp == "Instruction"]
        for k, idx in enumerate(insts):
            end_idx = insts[k + 1] if k + 1 < len(insts) else len(types)
            st, s_txt, s_ts = types[idx:end_idx], texts[idx:end_idx], ts[idx:end_idx]
            t0 = float(s_ts[0])
            fbs = [j for j, tp in enumerate(st) if tp == "Feedback"]
            sucs = [j for j, tp in enumerate(st) if tp == "Success"]
            t_raw_end = float(s_ts[sucs[-1]]) if sucs else float(s_ts[-1] + 3.0)
            raw_dur = t_raw_end - t0
            if raw_dur < 8.0 or raw_dur > 180.0:
                continue
            sid = f"qcook-{vid}-step{k:02d}"
            inst = s_txt[0].strip()

            if fbs:
                t_fb = float(s_ts[fbs[0]])
                fb_text = s_txt[fbs[0]].strip()
                if t_fb - t0 < 1.5 or t_raw_end - t_fb < 1.5:
                    continue
                q_idx = int(det_u(sid + "_qdur", 0.0, 0.9999) * len(raw_succ_durs))
                target_dur = min(raw_dur, raw_succ_durs[q_idx])
                u = det_u(sid + "_pos", 0.10, 0.90)
                cs = t_fb - u * target_dur
                ce = cs + target_dur
                if cs < t0:
                    cs = t0
                    ce = min(t_raw_end, cs + target_dur)
                if ce > t_raw_end:
                    ce = t_raw_end
                    cs = max(t0, ce - target_dur)
                dur = ce - cs
                rel_err = round(t_fb - cs, 2)
                if dur < 8.0 or rel_err < 0.8 or dur - rel_err < 0.8:
                    continue
                ev_s = round(max(0.0, rel_err - min(3.0, 0.12 * dur)), 2)
                ev_e = round(min(dur, rel_err + min(2.0, 0.08 * dur)), 2)
                raw_steps.append({
                    "sample_id": sid, "video_id": vid, "video_path": str(vp), "split": split,
                    "instruction": inst, "outcome": "failure",
                    "t_clip_start": round(cs, 3), "t_clip_end": round(ce, 3), "duration": round(dur, 2),
                    "first_failure_time": rel_err, "evidence_interval": [ev_s, ev_e],
                    "taxonomy": classify_taxonomy(fb_text), "involved_entities": extract_entities(inst + " " + fb_text),
                    "feedback_text": fb_text,
                })
            elif sucs:
                ce = t_raw_end
                cs = max(t0, ce - 65.0)
                dur = ce - cs
                if dur < 8.0:
                    continue
                ev_s, ev_e = round(max(0.0, dur * 0.70), 2), round(dur, 2)
                raw_steps.append({
                    "sample_id": sid, "video_id": vid, "video_path": str(vp), "split": split,
                    "instruction": inst, "outcome": "success",
                    "t_clip_start": round(cs, 3), "t_clip_end": round(ce, 3), "duration": round(dur, 2),
                    "first_failure_time": None, "evidence_interval": [ev_s, ev_e],
                    "taxonomy": "none", "involved_entities": extract_entities(inst),
                    "feedback_text": None,
                })

    audit_all = audit_subset(raw_steps)
    audit_test = audit_subset([r for r in raw_steps if r["split"] == "test"])
    print("DOUBLE-SHORTCUT AUDIT (ALL):", json.dumps(audit_all), flush=True)
    print("DOUBLE-SHORTCUT AUDIT (TEST):", json.dumps(audit_test), flush=True)

    N_FRAMES = 12
    tasks = []
    step_rel_ts = {}
    for s in raw_steps:
        t0, t1 = s["t_clip_start"], s["t_clip_end"]
        dur = t1 - t0
        rel_ts = [round(dur * (i + 0.5) / N_FRAMES, 2) for i in range(N_FRAMES)]
        abs_ts = [t0 + rt for rt in rel_ts]
        step_rel_ts[s["sample_id"]] = rel_ts
        od = OUT_ROOT / "frames_12f" / s["sample_id"]
        tasks.append((s["video_path"], s["sample_id"], abs_ts, od, 384))

    print(f"Extracting {len(tasks)*N_FRAMES} frames (12f @ 384px) across 16 workers...", flush=True)
    ok_paths = {}
    errs = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for sid, paths, err in ex.map(extract_clip_frames, tasks):
            if err:
                errs += 1
            else:
                ok_paths[sid] = paths
    print(f"Extracted {len(ok_paths)} clips successfully ({errs} errors)", flush=True)

    by_split = {"train": [], "dev": [], "test": []}
    for s in raw_steps:
        sid = s["sample_id"]
        if sid not in ok_paths:
            continue
        rel_ts = step_rel_ts[sid]
        dur, inst, ents, ev = s["duration"], s["instruction"], s["involved_entities"], s["evidence_interval"]
        if s["outcome"] == "success":
            think = (
                f"Reviewing the egocentric cooking clip (duration {dur:.2f}s) for instruction: '{inst}'. "
                f"Tracking {', '.join(ents)} across t={rel_ts[0]:.2f}s to t={rel_ts[-1]:.2f}s, the actor performs "
                f"the requested action properly without violating quantity, ingredient, or order constraints, "
                f"completing the step within [{ev[0]:.2f}s, {ev[1]:.2f}s]."
            )
            explanation = f"The cooking step is executed correctly with completion observed in [{ev[0]:.2f}s, {ev[1]:.2f}s]."
            gt_obj = {
                "outcome": "success", "first_failure_time": None, "evidence_interval": ev,
                "taxonomy": "none", "involved_entities": ents, "explanation": explanation,
            }
        else:
            fft, tax, fb = s["first_failure_time"], s["taxonomy"], s["feedback_text"]
            think = (
                f"Reviewing the egocentric cooking clip (duration {dur:.2f}s) for instruction: '{inst}'. "
                f"Tracking {', '.join(ents)} chronologically across the clip, the earliest instruction-violating mistake ({tax}) "
                f"emerges around t={fft:.2f}s (evidence [{ev[0]:.2f}s, {ev[1]:.2f}s]): {fb}"
            )
            explanation = f"First mistake ({tax}) around t={fft:.2f}s: {fb}"
            gt_obj = {
                "outcome": "failure", "first_failure_time": fft, "evidence_interval": ev,
                "taxonomy": tax, "involved_entities": ents, "explanation": explanation,
            }
        user_prompt = build_user_prompt(inst, rel_ts, dur, domain_hint="egocentric cooking", candidate_entities=None)
        assistant_text = f"<think>\n{think}\n</think>\n```json\n{json.dumps(gt_obj, ensure_ascii=False)}\n```"
        row = {
            "sample_id": sid, "source": "qualcomm_ego_mistake_clean", "video_id": s["video_id"],
            "video_path": s["video_path"], "t_clip_start": s["t_clip_start"], "t_clip_end": s["t_clip_end"],
            "split": s["split"], "images": ok_paths[sid], "timestamps": rel_ts, "instruction": inst,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_text},
            ],
            "gt": {
                "outcome": s["outcome"], "first_failure_time": s["first_failure_time"],
                "evidence_interval": ev, "first_divergence_interval": ev if s["outcome"] == "failure" else None,
                "downstream_consequence_interval": None, "taxonomy": s["taxonomy"],
                "involved_entities": ents, "feedback_text": s["feedback_text"],
                "duration": dur, "is_real": True, "task_domain": "egocentric_cooking",
            },
        }
        by_split[s["split"]].append(row)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sp, rows in by_split.items():
        p = OUT_ROOT / f"qualcomm_{sp}.jsonl"
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {p}: {len(rows)} rows", flush=True)

    with open(OUT_ROOT / "double_shortcut_audit.json", "w") as f:
        json.dump({
            "all": audit_all,
            "test": audit_test,
            "video_splits": {"train": sorted(train_vids), "dev": sorted(dev_vids), "test": sorted(test_vids)},
        }, f, indent=2)


if __name__ == "__main__":
    main()
