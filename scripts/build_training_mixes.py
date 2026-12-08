"""Build disjoint Balanced SFT and Multimodal GRPO mixes using double-shortcut-free Qualcomm Clean."""
from __future__ import annotations
import json, random
from pathlib import Path

M5_TRAIN = Path("data/synthetic/m5_train_dewm.jsonl")
QC_TRAIN = Path("data/qualcomm_clean/qualcomm_train.jsonl")
OUT_DIR = Path("data/train_mixes_clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    m5 = [json.loads(l) for l in open(M5_TRAIN) if l.strip()]
    qc = [json.loads(l) for l in open(QC_TRAIN) if l.strip()]

    rng = random.Random(20261208)
    by_stratum = {}
    for r in m5:
        by_stratum.setdefault((r["gt"]["task_domain"], r["gt"]["outcome"]), []).append(r)

    m5_sft, m5_grpo = [], []
    for key, items in sorted(by_stratum.items()):
        rng.shuffle(items)
        half = len(items) // 2
        m5_sft.extend(items[:half])
        m5_grpo.extend(items[half:])

    rng.shuffle(m5_sft)
    # Balanced SFT: ~1020 Real Qualcomm (3x) + ~900 Domain-Randomized M5_A = 1920 -> 120 opt steps @ bs=16
    sft_rows = [{"messages": r["messages"], "images": r["images"]} for r in (m5_sft[:900] + qc + qc + qc)]
    rng.shuffle(sft_rows)

    # Disjoint GRPO pool: 700 balanced M5_B (350 fail + 350 succ) + 2x Real Qualcomm
    rng.shuffle(m5_grpo)
    m5_f = [r for r in m5_grpo if r["gt"]["outcome"] == "failure"][:350]
    m5_s = [r for r in m5_grpo if r["gt"]["outcome"] == "success"][:350]
    grpo_pool = m5_f + m5_s + qc + qc
    rng.shuffle(grpo_pool)

    with open(OUT_DIR / "sft_balanced_clean.jsonl", "w") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(OUT_DIR / "grpo_clean.jsonl", "w") as f:
        for r in grpo_pool:
            f.write(json.dumps({
                "messages": r["messages"][:2],
                "images": r["images"],
                "gt_json": json.dumps(r["gt"], ensure_ascii=False),
            }, ensure_ascii=False) + "\n")

    print(f"Wrote sft_balanced_clean.jsonl ({len(sft_rows)} rows) and grpo_clean.jsonl ({len(grpo_pool)} rows)")


if __name__ == "__main__":
    main()
