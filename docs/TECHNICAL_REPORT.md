# TraceVLM Technical Report

## 1. Problem Formulation & Anti-Shortcut Methodology

TraceVLM studies **evidence-grounded first-failure localization in procedural videos**: given a procedural instruction and chronologically sampled video frames, a single Vision-Language Model (`Qwen3-VL-4B-Instruct`) must jointly:
1. Determine whether the execution succeeds or fails (`outcome`);
2. Localize the **earliest observable instruction-breaking event** (`first_failure_time`, `evidence_interval`), explicitly separating it from salient **later downstream consequences**;
3. Emit a structured failure taxonomy (`taxonomy`), grounded `involved_entities`, and a concise `<think>` reasoning trace.

### Three-Layer Shortcut Audit

A recurring failure mode in multimodal temporal grounding benchmarks is unintended shortcut leakage. TraceVLM enforces three explicit audits:

1. **Visual Timestamp OCR Shortcut (Synthetic M5/M6)**: Synthetic procedural videos originally rendered a bottom timestamp bar (`y=282..320`). We physically crop `frame[:282, :, :]` and inject temporal coordinates solely via frame-interleaved text anchors (`Frame k (t=X.XXs): <image>`). On M6 unseen domains, our final GRPO model achieves `0.9833` Macro-F1 and `0.4042s` E2E MAE *without* visual timestamps, outperforming the watermarked view (`0.9666` / `0.5944s`).
2. **Duration-to-Outcome Leakage (Real Qualcomm Ego-Mistake)**: Raw failed cooking steps in Qualcomm Interactive Cooking include post-mistake recovery, making raw failure clips 2.2x longer than success clips (median `52.0s` vs `24.0s`). We match failure clip durations to the empirical success duration distribution strictly inside each real step's `[t_start, t_end]`, reducing duration-only classification AUROC on the 9 locked test videos to **`0.4694`** (chance = `0.50`).
3. **Tail-Window Temporal Shortcut (Real Qualcomm Ego-Mistake)**: If failure clips were tightly cropped around `t_fb + Uniform(2.5, 8.5)`, a blind `duration - 5.5s` heuristic would trivially achieve `MAE = 1.50s` without viewing any frames. To eliminate this shortcut completely, we place the real mistake at a wide randomized relative position `u ~ Uniform(0.10, 0.90)` inside the duration-matched window. On the locked 115-step test set (`results/audits/qualcomm_double_shortcut_audit.json`):
   - Failure tails `duration - first_failure_time` span **`[1.28s, 54.85s]`**;
   - Relative mistake positions `first_failure_time / duration` span **`[0.101, 0.913]`**;
   - Oracle-tuned blind `duration - 8.5s` achieves `MAE = 8.45s` (`<=3s = 30.3%`);
   - Oracle-tuned blind constant `9.5s` achieves `MAE = 8.16s`;
   - Oracle-tuned blind midpoint ratio `0.54 * duration` achieves `MAE = 5.21s`.

---

## 2. Training Pipeline (4×RTX 4090)

- **Disjoint Data Splits**:
  - **Synthetic M5** (de-watermarked, 8 frames/clip): 2,400 train split 50/50 into disjoint SFT (`M5_A`) and GRPO (`M5_B`) pools; 300 dev; 300 locked holdout.
  - **Synthetic M6** (evaluation-only, 3 unseen domains: `recipe_preparation`, `equipment_maintenance`, `document_workflow`): 180 locked holdout (de-watermarked & watermarked views).
  - **Real Qualcomm Ego-Mistake** (12 frames/clip @ 384px): 39 real egocentric videos strictly partitioned by Video ID into 26 train (341 steps) / 4 dev (49 steps) / 9 locked test (115 steps: 66 fail, 49 success).
- **Stage 1 — Domain-Randomized Balanced CoT SFT (`scripts/train_sft_light.py`)**:
  - Error analysis of un-augmented 240-step Heavy SFT revealed classic *SFT Memorization*: despite reading `"MISSING"` and `"DOWNSTREAM ALERT"` inside `<think>`, it defaulted to memorized M5 phrasing and collapsed M6 unseen-domain failure recall to `21.1%` (`Outcome Macro-F1 = 0.5329`).
  - Replacing Heavy SFT with **120-step Domain-Randomized Balanced SFT** (3x real 12-frame Qualcomm + 0.7x video-consistent photometrically jittered `M5_A`, LoRA `r=48/alpha=96` across all LLM linears + visual merger `linear_fc1/fc2`, assistant-only loss masking) lifted M6 unseen-domain Outcome Macro-F1 to **`0.9833`** and achieved `5.01s` Det MAE on double-shortcut-free Qualcomm (beating all blind heuristics).
- **Stage 2 — 4×RTX 4090 Multimodal GRPO / RLVR (`scripts/train_grpo_ddp.py`)**:
  - Online PyTorch DDP GRPO (`G=4`, 8 prompts/step = 32 rollouts/step, `beta=0.035`, `lr=1.2e-5`, `temperature=0.90`, `max_pixels=120000`) with **adapter-disabled zero-extra-VRAM reference logprobs** and the Schulman unbiased per-token KL estimator (`mean_kl = 0.00049` on balanced->GRPO, `0.01801` on light->GRPO; zero NaN/OOM).
  - Optimizes 5 deterministic verifiable rewards: `r_format` (`0..0.5`), `r_outcome` (`0..1.5`), `r_temporal` (`0..2.0`), `r_anti_downstream` (`-1.0..+0.5`), and `r_grounding` (`0..1.0`).

---

## 3. Complete Results & Statistical Verification

### 3.1 Cross-Domain Unseen Synthetic (M6 De-Watermarked, 180 Videos)

| Model | Schema | Outcome F1 | Fail Rec | Succ Spec | Entity F1 | E2E MAE (s) | Det MAE (s) | <=0.25s | <=0.50s | Hit@1 | DS Conf | tIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-VL-4B Base` | 69.4% | 0.7648 | 81.1% | 50.0% | 0.6142 | 1.1625 | 0.5017 | 38.9% | 58.9% | 58.9% | 37.8% | 0.0914 |
| `Qwen3-VL-8B Base` | 92.2% | 0.9578 | 84.4% | 100.0% | 0.8247 | 1.0694 | 0.5296 | 40.0% | 60.0% | 60.0% | 37.8% | 0.0895 |
| `Heavy SFT (240st, no DR)` | 100.0% | 0.5329 | 21.1% | 100.0% | 0.7155 | 3.1764 | 0.0987 | 20.0% | 21.1% | 21.1% | 78.9% | 0.1328 |
| `Light SFT (60st, DR)` | 100.0% | 0.4391 | 97.8% | 11.1% | 0.7744 | 0.4487 | 0.3680 | 54.4% | 73.3% | 64.4% | 12.2% | 0.3633 |
| `Light SFT + GRPO (80st)` | 100.0% | 0.9667 | 94.4% | 98.9% | 0.7692 | 0.5861 | 0.3853 | 51.1% | 68.9% | 62.2% | 15.6% | 0.2878 |
| `Balanced SFT (120st, DR)` | 100.0% | 0.9833 | 97.8% | 98.9% | 0.7209 | 0.4292 | 0.3480 | 62.2% | 76.7% | 75.6% | 16.7% | 0.4445 |
| **`Balanced SFT + GRPO (60st)`** | **100.0%** | **0.9833** | **97.8%** | **98.9%** | **0.7242** | **0.4042** | **0.3224** | **65.6%** | **80.0%** | **80.0%** | **14.4%** | **0.4969** |

- Scaling `4B -> 8B` zero-shot produces **zero improvement** on downstream consequence confusion (`37.8%` vs `37.8%`).
- `Balanced SFT + GRPO (4B)` reduces E2E MAE by `-0.665s` (95% CI `[-0.965, -0.372]`), cuts downstream confusion by `-23.3pp` (`[-33.8, -12.5]`), and raises tIoU over `Balanced SFT` by `+0.0524` (`[+0.004, +0.104]`).

### 3.2 Double-Shortcut-Free Real Qualcomm Ego-Mistake (115 Locked Steps / 9 Unseen Videos)

| Model | Det/66 | Outcome F1 | Succ Spec | Entity F1 | E2E MAE | Det MAE | Blind Tail MAE | Blind Ratio MAE | `corr(t)` | `corr(tail)` | <=3s | <=5s | tIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-VL-4B Base` | 17 | 0.4549 | 65.3% | 0.5117 | 22.39s | 12.47s | 9.09s | 6.24s | +0.205 | +0.252 | 4.5% | 12.1% | 0.0349 |
| `Qwen3-VL-8B Base` | 21 | 0.4600 | 59.2% | 0.4712 | 21.27s | 6.65s | 8.16s | 4.86s | +0.715 | +0.753 | 10.6% | 18.2% | 0.0506 |
| **`Balanced SFT (4B)`** | **37** | **0.6082** | 67.3% | **0.7767** | **13.17s** | **5.01s** | 9.29s | 5.63s | **+0.850** | **+0.809** | **27.3%** | **36.4%** | **0.1136** |
| `GRPO Uniform (4B)` | 32 | 0.5908 | **73.5%** | 0.7489 | 15.81s | 5.53s | 8.80s | 4.73s | +0.779 | +0.768 | 22.7% | 30.3% | 0.0896 |
| `GRPO + Zoom-In (4B)` | 32 | 0.5908 | **73.5%** | 0.7496 | 15.79s | 5.49s | 8.80s | 4.73s | +0.776 | +0.768 | 24.2% | 31.8% | 0.0914 |

- **Honest SFT vs GRPO Trade-off on Real Video**: On the 115-step real test set, `Balanced SFT` attains the best recall (`56.1%`), Outcome F1 (`0.6082`), E2E MAE (`13.17s`), and Det MAE (`5.01s`, beating all blind heuristics), whereas `GRPO` pushes real-video `Success Specificity` to the highest level (`73.5%`, +14.3pp over 8B, +6.1pp over SFT) and delivers our best cross-domain synthetic M6 performance (`0.9833` F1 / `0.4042s` MAE / `14.4%` confusion / `0.4969` tIoU). Both models statistically significantly outperform `Qwen3-VL-8B-Instruct` zero-shot across Outcome F1, E2E MAE, Within ±3s, and Entity F1 (5,000-rep paired bootstrap 95% CIs in `results/audits/paired_bootstrap_and_blind_audit.json`).
