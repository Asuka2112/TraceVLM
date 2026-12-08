"""Complete blind-heuristic audit + 5,000-rep paired bootstrap 95% CI on double-shortcut-free TraceVLM."""
from __future__ import annotations
import json, math, random, statistics, sys
from pathlib import Path

sys.path.insert(0, "src/tracevlm")
from contracts import compute_entity_f1, compute_tiou, parse_tracevlm_output

EVAL_OLD = Path("outputs/eval")
EVAL_CLEAN = Path("outputs/eval_clean")


def find_pred_path(tag: str) -> Path:
    p1 = EVAL_CLEAN / tag / "predictions.jsonl"
    if p1.exists():
        return p1
    return EVAL_OLD / tag / "predictions.jsonl"


def preparse(tag: str):
    out = {}
    for line in open(find_pred_path(tag)):
        if not line.strip():
            continue
        r = json.loads(line)
        gt = r["gt"]
        dur = float(gt.get("duration", 4.0))
        obj, _, _ = parse_tracevlm_output(r["prediction_text"])
        pred_out = obj.get("outcome") if (obj and obj.get("outcome") in ("success", "failure")) else "invalid"
        pred_ents = obj.get("involved_entities") if (obj and isinstance(obj.get("involved_entities"), list)) else []
        ef1 = compute_entity_f1(pred_ents, gt.get("involved_entities") or [])
        is_fail = (gt["outcome"] == "failure")
        e2e_mae = det_mae = w025 = w050 = w3 = w5 = tiou = ds_conf = None
        pred_t = gt_t = None
        if is_fail:
            gt_t = float(gt["first_failure_time"])
            fft = obj.get("first_failure_time") if obj else None
            ev = obj.get("evidence_interval") if obj else None
            if pred_out == "failure" and isinstance(fft, (int, float)) and not math.isnan(fft):
                pred_t = float(fft)
                err = abs(pred_t - gt_t)
                e2e_mae = err
                det_mae = err
                w025 = 1.0 if err <= 0.25 else 0.0
                w050 = 1.0 if err <= 0.50 else 0.0
                w3 = 1.0 if err <= 3.0 else 0.0
                w5 = 1.0 if err <= 5.0 else 0.0
                tiou = compute_tiou(ev, gt.get("evidence_interval"))
                fd_iv = gt.get("first_divergence_interval") or gt.get("evidence_interval")
                ds_iv = gt.get("downstream_consequence_interval")
                if ds_iv and fd_iv:
                    in_fd = (fd_iv[0] - 0.125) <= pred_t <= (fd_iv[1] + 0.125)
                    in_ds = ds_iv[0] <= pred_t <= ds_iv[1]
                    ds_conf = 1.0 if (in_ds and not in_fd) else 0.0
            else:
                e2e_mae = dur
                w025 = w050 = w3 = w5 = tiou = 0.0
                if gt.get("downstream_consequence_interval"):
                    ds_conf = 1.0
        out[r["sample_id"]] = {
            "gt_out": gt["outcome"], "pred_out": pred_out, "dur": dur,
            "ef1": ef1, "reward": r["reward"]["total"], "is_fail": is_fail,
            "e2e_mae": e2e_mae, "det_mae": det_mae, "pred_t": pred_t, "gt_t": gt_t,
            "w025": w025, "w050": w050, "w3": w3, "w5": w5, "tiou": tiou, "ds_conf": ds_conf,
        }
    return out


def agg(items):
    f1s = []
    for lb in ("success", "failure"):
        tp = sum(1 for x in items if x["gt_out"] == lb and x["pred_out"] == lb)
        fp = sum(1 for x in items if x["gt_out"] != lb and x["pred_out"] == lb)
        fn = sum(1 for x in items if x["gt_out"] == lb and x["pred_out"] != lb)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
    fails = [x for x in items if x["is_fail"]]
    nf = max(1, len(fails))
    dets = [x for x in fails if x["det_mae"] is not None]
    dsc = [x["ds_conf"] for x in fails if x["ds_conf"] is not None]
    return {
        "outcome_macro_f1": sum(f1s) / 2.0,
        "failure_recall": sum(1 for x in fails if x["pred_out"] == "failure") / nf,
        "entity_f1": sum(x["ef1"] for x in items) / len(items),
        "mean_reward": sum(x["reward"] for x in items) / len(items),
        "e2e_boundary_mae_s": sum(x["e2e_mae"] for x in fails) / nf,
        "det_boundary_mae_s": (sum(x["det_mae"] for x in dets) / len(dets)) if dets else None,
        "within_0.25s": sum(x["w025"] for x in fails) / nf,
        "within_0.50s": sum(x["w050"] for x in fails) / nf,
        "within_3s": sum(x["w3"] for x in fails) / nf,
        "within_5s": sum(x["w5"] for x in fails) / nf,
        "mean_tiou": sum(x["tiou"] for x in fails) / nf,
        "downstream_confusion_rate": (sum(dsc) / len(dsc)) if dsc else None,
    }


def corr(a, b):
    if len(a) < 3:
        return 0.0
    ma, mb = statistics.mean(a), statistics.mean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa > 0 and sb > 0 else 0.0


print("=== 1. DOUBLE-SHORTCUT-FREE QUALCOMM BLIND-HEURISTIC COMPARISON ===")
blind_audit = {}
for tag in ["base4b_qclean", "base8b_qclean", "sft_bal_clean_qclean", "grpo_clean_qclean_uniform", "grpo_clean_qclean_zoom"]:
    data = list(preparse(tag).values())
    fails = [x for x in data if x["is_fail"]]
    dets = [x for x in fails if x["pred_t"] is not None]
    det_act = [abs(x["pred_t"] - x["gt_t"]) for x in dets]
    det_tail = [abs(max(0.0, x["dur"] - 8.5) - x["gt_t"]) for x in dets]
    det_ratio = [abs(0.54 * x["dur"] - x["gt_t"]) for x in dets]
    e2e_act = [x["e2e_mae"] for x in fails]
    e2e_tail = [abs(max(0.0, x["dur"] - 8.5) - x["gt_t"]) if x["pred_t"] is not None else x["dur"] for x in fails]
    e2e_ratio = [abs(0.54 * x["dur"] - x["gt_t"]) if x["pred_t"] is not None else x["dur"] for x in fails]
    c_tail = corr([x["dur"] - x["pred_t"] for x in dets], [x["dur"] - x["gt_t"] for x in dets])
    c_ratio = corr([x["pred_t"] / x["dur"] for x in dets], [x["gt_t"] / x["dur"] for x in dets])
    c_abs = corr([x["pred_t"] for x in dets], [x["gt_t"] for x in dets])
    rec = {
        "n_det": len(dets), "n_fail": len(fails),
        "det_mae_actual": round(sum(det_act) / len(det_act), 4),
        "det_mae_blind_tail_8.5": round(sum(det_tail) / len(det_tail), 4),
        "det_mae_blind_ratio_0.54": round(sum(det_ratio) / len(det_ratio), 4),
        "e2e_mae_actual": round(sum(e2e_act) / len(e2e_act), 4),
        "e2e_mae_blind_tail_8.5": round(sum(e2e_tail) / len(e2e_tail), 4),
        "e2e_mae_blind_ratio_0.54": round(sum(e2e_ratio) / len(e2e_ratio), 4),
        "corr_abs_time": round(c_abs, 4),
        "corr_tail": round(c_tail, 4),
        "corr_ratio": round(c_ratio, 4),
    }
    blind_audit[tag] = rec
    print(f"{tag:28s} | det={rec['n_det']:2d}/66 | DetMAE: act={rec['det_mae_actual']:.2f}s vs tail={rec['det_mae_blind_tail_8.5']:.2f}s vs ratio={rec['det_mae_blind_ratio_0.54']:.2f}s | E2E: act={rec['e2e_mae_actual']:.2f}s vs tail={rec['e2e_mae_blind_tail_8.5']:.2f}s | corr(t)={c_abs:+.3f} corr(tail)={c_tail:+.3f} corr(ratio)={c_ratio:+.3f}")


def boot_compare(tag_a, tag_b, mks, n_boot=5000, seed=20261208):
    a, b = preparse(tag_a), preparse(tag_b)
    keys = sorted(set(a) & set(b))
    va, vb = [a[k] for k in keys], [b[k] for k in keys]
    sa, sb = agg(va), agg(vb)
    rng = random.Random(seed)
    n = len(keys)
    deltas = {mk: [] for mk in mks}
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ba, bb = agg([va[i] for i in idxs]), agg([vb[i] for i in idxs])
        for mk in mks:
            if ba[mk] is not None and bb[mk] is not None:
                deltas[mk].append(bb[mk] - ba[mk])
    res = {}
    for mk in mks:
        ds = sorted(deltas[mk])
        res[mk] = {
            "a": round(sa[mk], 4), "b": round(sb[mk], 4),
            "delta": round(sb[mk] - sa[mk], 4),
            "ci95": [round(ds[int(0.025 * len(ds))], 4), round(ds[int(0.975 * len(ds))], 4)],
        }
    return res


print("\n=== 2. 5,000-REPLICATE PAIRED BOOTSTRAP 95% CI ===")
pairs = [
    ("M6_dewm: GRPO_clean vs Base4B", "base4b_m6_dewm", "grpo_clean_m6_dewm", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_0.25s", "within_0.50s", "downstream_confusion_rate", "mean_tiou", "mean_reward"]),
    ("M6_dewm: GRPO_clean vs Base8B", "base8b_m6_dewm", "grpo_clean_m6_dewm", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_0.25s", "within_0.50s", "downstream_confusion_rate", "mean_tiou", "mean_reward"]),
    ("M6_dewm: GRPO_clean vs BalSFT_clean", "sft_bal_clean_m6_dewm", "grpo_clean_m6_dewm", ["e2e_boundary_mae_s", "within_0.50s", "downstream_confusion_rate", "mean_tiou", "mean_reward"]),
    ("Qualcomm_clean: BalSFT vs Base4B", "base4b_qclean", "sft_bal_clean_qclean", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_3s", "within_5s", "mean_tiou", "entity_f1", "mean_reward"]),
    ("Qualcomm_clean: BalSFT vs Base8B", "base8b_qclean", "sft_bal_clean_qclean", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_3s", "within_5s", "mean_tiou", "entity_f1", "mean_reward"]),
    ("Qualcomm_clean: GRPO_zoom vs Base4B", "base4b_qclean", "grpo_clean_qclean_zoom", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_3s", "within_5s", "mean_tiou", "entity_f1", "mean_reward"]),
    ("Qualcomm_clean: GRPO_zoom vs Base8B", "base8b_qclean", "grpo_clean_qclean_zoom", ["outcome_macro_f1", "e2e_boundary_mae_s", "within_3s", "within_5s", "mean_tiou", "entity_f1", "mean_reward"]),
]
boot_out = {}
for title, ta, tb, mks in pairs:
    res = boot_compare(ta, tb, mks)
    boot_out[title] = res
    print(f"\n--- {title} ---")
    for mk, v in res.items():
        print(f"  {mk:26s}: {v['a']} -> {v['b']} | delta={v['delta']:+.4f} | 95% CI={v['ci95']}")

# GRPO telemetry
rows = [json.loads(l) for l in open("outputs/grpo_bal_clean_4b/grpo_history.jsonl") if l.strip()]
k = max(1, len(rows) // 10)
tel = {
    "steps": len(rows), "rollouts": rows[-1]["rollouts_cum"],
    "first10_r": round(sum(r["total_reward"] for r in rows[:k]) / k, 4),
    "last10_r": round(sum(r["total_reward"] for r in rows[-k:]) / k, 4),
    "mean_nz_adv": round(sum(r["non_zero_adv_ratio"] for r in rows) / len(rows), 4),
    "mean_kl": round(sum(r["mean_kl"] for r in rows) / len(rows), 5),
}
print("\n=== 3. GRPO CLEAN TELEMETRY ===", json.dumps(tel))

with open("outputs/clean_full_audit.json", "w") as f:
    json.dump({"blind_heuristic_audit": blind_audit, "paired_bootstrap": boot_out, "grpo_telemetry": tel}, f, indent=2)
