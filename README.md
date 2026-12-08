# TraceVLM

**Evidence-Grounded First-Failure Localization in Procedural Videos via Domain-Randomized CoT SFT & Multimodal GRPO (RLVR).**

TraceVLM addresses a core challenge in procedural video understanding: not merely detecting *whether* a procedure fails, but localizing the **earliest observable instruction-breaking event (first divergence)**, distinguishing it from salient **later downstream consequences**, and grounding the diagnosis in structured timestamps, failure taxonomy, and involved entities.

Built on `Qwen3-VL-4B-Instruct` using **4×RTX 4090**, TraceVLM enforces strict **anti-shortcut data audits** across both controlled counterfactual benchmarks and real-world egocentric procedural videos (**Qualcomm Interactive Cooking Ego-Mistake**, 12 frames/clip, strictly video-disjoint, zero duration shortcut, zero tail-window shortcut), diagnoses and resolves cross-domain SFT memorization (*"SFT Memorizes, RL Generalizes"*), and trains a unified `<think>` + Structured JSON policy via **Multimodal GRPO with 5 Verifiable Rewards**.

---

## Headline Results

All evaluations use deterministic greedy decoding (`do_sample=False`) on strictly locked, zero-overlap test sets with **explicit blind-heuristic baselines** and **5,000-replicate paired bootstrap 95% confidence intervals**.

### 1. Cross-Domain Unseen Procedural Videos (M6 De-Watermarked Holdout, 3 Unseen Domains / 180 Videos)

> All visual timestamp bars are physically cropped (`y >= 282`) and replaced by frame-interleaved temporal anchors (`Frame k (t=X.XXs): <image>`), eliminating OCR shortcuts. Blind median predictor (`1.438s`) achieves `MAE = 0.6250s`, `<=0.25s = 33.3%`, `<=0.50s = 33.3%`.

| Model (4×RTX 4090) | Schema | Outcome Macro-F1 | Fail Recall | Succ Spec | Tax Acc | Entity F1 | E2E MAE (s) | Det MAE (s) | <=0.25s | <=0.50s | Hit@1 | Downstream Conf | Mean tIoU | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Blind Median (`1.438s`)* | — | — | — | — | — | — | — | *0.6250* | *33.3%* | *33.3%* | — | — | — | — |
| `Qwen3-VL-4B-Instruct` (Zero-shot) | 69.4% | 0.7648 | 81.1% | 50.0% | 40.6% | 0.6142 | 1.1625 | 0.5017 | 38.9% | 58.9% | 58.9% | 37.8% | 0.0914 | 2.4692 |
| `Qwen3-VL-8B-Instruct` (Zero-shot) | 92.2% | 0.9578 | 84.4% | 100.0% | 70.0% | 0.8247 | 1.0694 | 0.5296 | 40.0% | 60.0% | 60.0% | 37.8% | 0.0895 | 3.6290 |
| `Heavy SFT` (240 steps, no DR) | 100.0% | 0.5329 | 21.1% | 100.0% | 58.3% | 0.7155 | 3.1764 | 0.0987 | 20.0% | 21.1% | 21.1% | 78.9% | 0.1328 | 3.4103 |
| `Light SFT` (60 steps, DR) | 100.0% | 0.4391 | 97.8% | 11.1% | 26.1% | 0.7744 | 0.4487 | 0.3680 | 54.4% | 73.3% | 64.4% | 12.2% | 0.3633 | 2.3750 |
| `Light SFT + GRPO` (80 steps, 2,560 rollouts) | 100.0% | 0.9667 | 94.4% | 98.9% | 74.4% | 0.7692 | 0.5861 | 0.3853 | 51.1% | 68.9% | 62.2% | 15.6% | 0.2878 | 4.4846 |
| `Balanced SFT` (120 steps, DR) | 100.0% | 0.9833 | 97.8% | 98.9% | 75.0% | 0.7209 | 0.4292 | 0.3480 | 62.2% | 76.7% | 75.6% | 16.7% | 0.4445 | 4.5856 |
| **`TraceVLM GRPO` (Final, 4B)** | **100.0%** | **0.9833** | **97.8%** | **98.9%** | **74.4%** | **0.7242** | **0.4042** | **0.3224** | **65.6%** | **80.0%** | **80.0%** | **14.4%** | **0.4969** | **4.6304** |
| *Watermark Ablation (`TraceVLM GRPO` on M6 wm)* | *100.0%* | *0.9666* | *93.3%* | *100.0%* | *70.0%* | *0.7274* | *0.5944* | *0.3512* | *61.1%* | *72.2%* | *72.2%* | *21.1%* | *0.4421* | *4.5189* |
| *In-Domain M5 Holdout (300 de-wm videos)* | *100.0%* | *1.0000* | *100.0%* | *100.0%* | *66.7%* | *1.0000* | *0.0133* | *0.0133* | *97.3%* | *100.0%* | *99.3%* | *0.0%* | *0.8691* | *5.2699* |

- **vs `Qwen3-VL-8B` Zero-shot (5,000-rep 95% CI)**: E2E MAE **`-0.665s [-0.965, -0.372]`** (-62.2%), Within ±0.25s **`+25.6pp [+11.8, +39.3]`**, Within ±0.50s **`+20.0pp [+9.2, +30.5]`**, Downstream Confusion **`-23.3pp [-33.8, -12.5]`** (2.6x lower), Mean tIoU **`+0.407 [+0.333, +0.482]`** (5.55x).
- **GRPO over Balanced SFT**: Improves E2E MAE (`0.429s -> 0.404s`), Det MAE (`0.348s -> 0.322s`), Within ±0.50s (`76.7% -> 80.0%`), Hit@1 (`75.6% -> 80.0%`), Downstream Confusion (`16.7% -> 14.4%`), and Mean tIoU (`0.4445 -> 0.4969`, **95% CI `[+0.004, +0.104]`**).
- **Zero OCR Shortcut**: De-watermarked (`0.9833` F1 / `0.404s` MAE / `14.4%` confusion) outperforms watermarked (`0.9666` / `0.594s` / `21.1%`).

### 2. Double-Shortcut-Free Real-World Egocentric Cooking Mistakes (Qualcomm Locked Test: 9 Unseen Videos / 115 Steps, 12 Frames/Clip)

> **Double-Shortcut Audit** (`results/audits/qualcomm_double_shortcut_audit.json`): Strictly video-disjoint split (26 train / 4 dev / 9 locked test videos; 505 total steps). Empirical duration-matched wide random windowing eliminates **both** outcome-duration leakage (**`duration-only AUROC = 0.4694`**, success median `20.0s` vs failure median `20.7s`) **and** tail-window temporal leakage (**tail spans `[1.28s, 54.85s]`**, relative mistake position spans **`[10.1%, 91.3%]`**; oracle-tuned blind tail `dur - 8.5s` gets `MAE = 8.45s`, oracle blind constant gets `MAE = 8.16s`, oracle blind ratio `0.54 * dur` gets `MAE = 5.21s`).

| Model / Inference | Zoom-In | Schema | Outcome Macro-F1 | Fail Recall | Succ Spec | Entity F1 | E2E MAE (s) | Det MAE (s) | Blind Tail MAE | Blind Ratio MAE | `corr(t)` | `corr(tail)` | Within ±3s | Within ±5s | Mean tIoU |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-VL-4B-Instruct` (Zero-shot) | No | 86.1% | 0.4549 | 27.3% | 65.3% | 0.5117 | 22.39 | 12.47 | 9.09 | 6.24 | +0.205 | +0.252 | 4.5% | 12.1% | 0.0349 |
| `Qwen3-VL-8B-Instruct` (Zero-shot) | No | 85.2% | 0.4600 | 31.8% | 59.2% | 0.4712 | 21.27 | 6.65 | 8.16 | 4.86 | +0.715 | +0.753 | 10.6% | 18.2% | 0.0506 |
| **`Balanced SFT` (120 steps, DR, 4B)** | No | **100.0%** | **0.6082** | **56.1%** | 67.3% | **0.7767** | **13.17** | **5.01** | *9.29* | *5.63* | **+0.850** | **+0.809** | **27.3%** | **36.4%** | **0.1136** |
| **`TraceVLM GRPO` (Uniform, 4B)** | No | **100.0%** | 0.5908 | 48.5% | **73.5%** | 0.7489 | 15.81 | 5.53 | *8.80* | *4.73* | +0.779 | +0.768 | 22.7% | 30.3% | 0.0896 |
| **`TraceVLM GRPO` (Coarse-to-Fine, 4B)** | **Yes** | **100.0%** | 0.5908 | 48.5% | **73.5%** | 0.7496 | 15.79 | 5.49 | *8.80* | *4.73* | +0.776 | +0.768 | 24.2% | 31.8% | 0.0914 |

- **Genuine Visual Temporal Grounding Beyond Every Blind Heuristic**: On the 37 failures detected by `Balanced SFT (4B)`, actual `Det MAE = 5.01s` beats **both** oracle blind tail (`9.29s`, -46%) **and** oracle blind ratio (`5.63s`, -11%), with **`corr(pred_t, gt_t) = +0.850`**, **`corr(pred_tail, gt_tail) = +0.809`**, and **`corr(pred_ratio, gt_ratio) = +0.279`**.
- **Statistically Significant Gains vs `Qwen3-VL-8B` Zero-shot (5,000-rep 95% CI)**:
  - `Balanced SFT (4B)` vs `8B Base`: Outcome Macro-F1 **`+0.148 [+0.031, +0.267]`**, E2E MAE **`-8.10s [-12.78, -3.76]`** (-38.1%), Within ±3s **`+16.7pp [+4.5, +29.4]`** (2.6x), Within ±5s **`+18.2pp [+4.7, +31.6]`** (2.0x), Entity F1 **`+30.6pp [+23.6, +37.8]`**.
  - `TraceVLM GRPO + Zoom (4B)` vs `8B Base`: Outcome Macro-F1 **`+0.131 [+0.013, +0.252]`**, Success Specificity **`73.5%`** (+14.3pp vs 8B, +6.1pp vs SFT), E2E MAE **`-5.48s [-10.70, -0.44]`**, Within ±3s **`+13.6pp [+1.5, +26.2]`**, Entity F1 **`+27.8pp [+21.2, +34.8]`**.

---

## Method Overview

1. **Unified `<think>` + Structured Grounding Contract** (`src/tracevlm/contracts.py`): Single-model end-to-end CoT reasoning followed by strict JSON (`outcome`, `first_failure_time`, `evidence_interval`, `taxonomy`, `involved_entities`, `explanation`).
2. **Double-Shortcut-Free Data Pipeline** (`scripts/build_synthetic_dataset.py`, `scripts/build_qualcomm_dataset.py`):
   - Physically strips synthetic timestamp bars (`y >= 282`) and injects frame-interleaved temporal anchors (`Frame k (t=X.XXs): <image>`).
   - Audits real cooking clips against **both** duration-to-outcome leakage (`AUROC = 0.4694`) and tail-window/ratio localization shortcuts (reporting oracle blind tail, ratio, and constant baselines alongside every model).
3. **Domain-Randomized Balanced SFT Cold-Start** (`scripts/train_sft_light.py`): 4-GPU PyTorch DDP LoRA (`q/k/v/o/gate/up/down_proj` + visual merger `linear_fc1/fc2`) with exact assistant-only response loss masking and video-consistent photometric domain randomization (3x real 12-frame Qualcomm + 0.7x synthetic counterfactual).
4. **Multimodal GRPO / RLVR** (`scripts/train_grpo_ddp.py`): 4-GPU PyTorch DDP online GRPO (`G=4`, adapter-disabled zero-extra-VRAM reference KL with Schulman unbiased per-token KL estimator) on a prompt pool disjoint from SFT, optimizing 5 verifiable rewards (`r_format`, `r_outcome`, `r_temporal`, `r_anti_downstream`, `r_grounding`).
5. **Coarse-to-Fine Temporal Zoom-In** (`scripts/eval_fast.py`): Pass 1 scans 12 uniform frames; on detected failures in long real videos (`>=14s`), Pass 2 re-extracts 12 high-density frames around the predicted window to refine `first_failure_time` and `evidence_interval`.

---

## Repository Structure

```text
TraceVLM/
├── src/tracevlm/
│   ├── contracts.py                    # Unified prompt, parser, metrics, and 5-way verifiable rewards
│   └── grpo_rewards.py                 # ms-swift ORM reward plugin wrappers
├── scripts/
│   ├── download_assets.py              # ModelScope dataset & 8B baseline download
│   ├── build_synthetic_dataset.py      # De-watermarked M5/M6 frame extraction & manifests
│   ├── build_qualcomm_dataset.py       # Double-shortcut-free 12-frame Qualcomm builder + audit
│   ├── build_training_mixes.py         # Disjoint SFT / GRPO splits
│   ├── train_sft_ddp.py                # 4-GPU DDP full CoT SFT
│   ├── train_sft_light.py              # 4-GPU DDP Domain-Randomized Balanced/Light SFT
│   ├── train_grpo_ddp.py               # 4-GPU DDP Multimodal GRPO (adapter-disabled ref KL)
│   ├── eval_fast.py                    # Fast batched multi-GPU evaluator + Coarse-to-Fine Zoom-In
│   └── run_bootstrap_and_blind_audit.py# Blind-heuristic & 5,000-rep paired bootstrap 95% CI audit
├── demo/
│   ├── server.py                       # Live Qwen3-VL inference + timeline HTTP API
│   └── index.html                      # Browser timeline & evidence-frame viewer
├── results/
│   ├── summaries/                      # Sanitized summary JSONs for all 16 locked runs
│   ├── training/                       # SFT & GRPO step-by-step telemetry logs
│   └── audits/                         # Double-shortcut audit & 5,000-rep paired bootstrap 95% CIs
├── docs/
│   ├── TECHNICAL_REPORT.md             # Full experimental report, shortcut audit & error analysis
│   └── RESUME_DESCRIPTION.md           # Big-tech resume descriptions & claim-to-file evidence audit
└── tests/
    └── test_contracts.py               # Unit tests for parser, tIoU, Entity F1, and rewards
```

---

## 中文核心亮点与简历级技术描述（Resume & Evidence Audit）

> 面向一线互联网大模型 / 多模态后训练（RLVR）/ 视频理解 / 具身智能算法岗的完整简历标准描述（含主力版、精简版、分方向投递策略与逐项文件溯源表）见 [`docs/RESUME_DESCRIPTION.md`](docs/RESUME_DESCRIPTION.md)。

- **双盲防捷径数据治理（核心亮点）**：在跨领域反事实合成集（M5/M6）基础上接入真实第一视角烹饪失误基准 **Qualcomm Interactive Cooking Ego-Mistake**（39 段视频 / 505 步，12 帧/片段，严格 Video-ID 零重叠划分）。执行三层防捷径审计：① 物理裁除合成视频底部时间戳并改为帧间交错时间锚点，彻底消除 OCR Shortcut；② 发现原始真实失败步长显著偏长后，通过**按自然成功时长分布匹配 + 失误位置 `[10%, 90%]` 宽随机截窗**同时消除**时长判错捷径（`AUROC = 0.4694`）**与**尾窗定位捷径（尾部跨度 `[1.28s, 54.85s]`，盲猜尾窗 MAE 达 `8.45s`、盲猜中位比 MAE `5.21s`）**。
- **瓶颈归因与域随机化冷启动**：补齐 `Qwen3-VL-4B/8B` 零样本基线，证实 4B→8B 对下游后果混淆零改善（均为 `37.78%`）；定位出 240 步 Heavy SFT 存在模板记忆导致未见域 Failure Recall 跌至 `21.1%`（*SFT Memorizes*），提出 **域随机化 Balanced CoT SFT（3×真实 12 帧 + 0.7×视频级光度域随机化合成，120 步，4×4090 DDP，assistant-only loss mask）**，将 M6 未见域 Outcome Macro-F1 拉升至 **`0.9833`**，并在无双捷径真实集上以 **`5.01s` Det MAE** 击败全部盲猜基线（`corr(t) = +0.850`, `corr(tail) = +0.809`）。
- **4×RTX 4090 多模态 GRPO（RLVR）**：自研 PyTorch DDP + PEFT 多模态 GRPO（Adapter-disabled 零额外显存 Reference KL + Schulman 无偏逐 Token KL 估计，与 SFT 零重叠 Prompt 池，`G=4`，无 NaN/OOM），设计含**下游后果混淆负惩罚（`-1.0`）**的五路可验证奖励。在 M6 跨领域去水印未见集上，GRPO 进一步将 E2E MAE 压至 **`0.4042s`**（-62.2% vs 8B，95% CI `[-0.965, -0.372]`）、Within ±0.50s 提至 **`80.0%`**（+20.0pp vs 8B）、下游混淆率降至 **`14.4%`**（较 8B 降 2.6×）、tIoU 显著提升至 **`0.4969`**（5.55× vs 8B，较 Balanced SFT 显著提升 95% CI `[+0.004, +0.104]`）；在无双捷径真实集上显著超越 8B 零样本（Outcome F1 `+0.131`、E2E MAE `-5.48s`、Success Specificity 提升至最高的 **`73.5%`**）。

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
```

### Run Live Timeline Demo (1×RTX 4090)
```bash
CUDA_VISIBLE_DEVICES=0 python demo/server.py \
  --model /path/to/grpo_bal_clean_4b_merged \
  --port 8088
```

## License & Artifact Boundary

Code and sanitized aggregate metrics are licensed under Apache-2.0 (`LICENSE`). Model checkpoints (`Qwen3-VL-4B/8B`) and raw Qualcomm Interactive Cooking videos are **not** redistributed in Git; use `scripts/download_assets.py` under their respective licenses.
