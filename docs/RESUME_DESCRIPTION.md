# TraceVLM — 大厂算法岗简历描述与证据溯源清单

> 本文档面向**国内一线互联网/大模型/多模态/具身智能大厂（如通义千问 Qwen、字节 Seed/豆包视觉、阶跃星辰、MiniMax、腾讯混元、蚂蚁、具身 VLA/VLM 团队）**的算法实习/校招简历标准编写。所有量化指标均基于**消除 OCR、时长与尾窗三重捷径后的双基准锁定评测**，并与 `results/summaries/*.json` 和 `results/audits/*.json` 一一对应。

---

## 一、标准主力项目版（推荐直接写入 1 页简历，替代轻量复现项目）

```markdown
TraceVLM｜面向程序性视频首次失误定位的多模态后训练（SFT + RLVR）          2026.07 - 2026.12
针对程序性视频中“最早指令违背事件”与“后续显性后果”易混淆、以及多模态后训练中常见的视觉捷径依赖与跨领域 SFT 过拟合问题，
基于 Qwen3-VL-4B 在 4×RTX 4090 上构建防捷径双基准数据链路、域随机化 CoT SFT 与多模态 GRPO（RLVR）端到端后训练系统。

防捷径基准构建与三层审计：
・ 构建双基准冻结评测体系：3 个训练未见领域的跨领域反事实集（M6，180 条）+ 真实世界第一视角烹饪失误数据集
  Qualcomm Interactive Cooking（39 段视频 / 505 步，12 帧/片段），严格执行 Video-ID 零重叠划分（Train 26 / Dev 4 / Locked Test 9 视频 115 步）。
・ 开展三层防捷径数据审计：① 物理裁除合成视频底部时间戳条并改用帧间交错时间锚点（Frame k (t=X.XXs): <image>），消除 OCR 捷径；
  ② 审计并根除真实集“时长泄漏 + 尾窗定位泄漏”双捷径：按自然成功时长分布匹配并做 [10%, 90%] 宽随机位置截窗，将时长判错 AUROC 压至 0.4694，
  尾部跨度拉宽至 [1.28s, 54.85s]（Oracle 盲猜尾窗 MAE=8.45s、盲猜中位比例 MAE=5.21s），确保所有定位指标均反映真实视觉理解。

瓶颈诊断与域随机化 CoT SFT：
・ 补齐 Qwen3-VL-4B/8B 零样本基线并开展消融，定位两大瓶颈：① 单纯扩大参数（4B→8B）对下游后果混淆零改善（均为 37.78%）；
  ② 常规 240 步 Heavy SFT 产生模板记忆（“SFT Memorizes”），致未见域 Failure Recall 骤降至 21.1%。
・ 提出域随机化 Balanced SFT（3×真实 12 帧 + 0.7×视频级光度域随机化合成，120 步，4×4090 DDP，LoRA r=48/alpha=96 覆盖 LLM 全线性层
  与视觉 Merger，assistant-only response loss mask），在保持 100% CoT/JSON 合规的同时将未见域 Outcome Macro-F1 拉升至 0.9833。

多模态 GRPO（RLVR）与长视频变焦推理：
・ 基于 PyTorch DDP + PEFT 自研 4×4090 多模态 GRPO 训练器：采用 Adapter-disabled 零额外显存 Reference KL 与 Schulman 无偏逐 Token KL 估计，
  在与 SFT 零重叠的 Prompt 池上开展 G=4 在线采样（累计 4,480 次多模态 rollout，无 NaN/OOM）；设计五路可验证奖励（Format、Outcome 守门、
  首次边界高斯衰减+tIoU、下游后果混淆负惩罚 -1.0、Taxonomy/Entity F1），并面向长视频实现 12 帧 Coarse-to-Fine 粗精两阶段变焦推理。

冻结评测与显著性验证（5,000 次成对 Bootstrap 95% CI + 盲猜对照）：
・ 跨领域未见去水印集（M6）：4B GRPO 全面超越 Qwen3-VL-8B 零样本与盲猜基线（0.625s）——Outcome Macro-F1 达 0.9833（8B 为 0.9578、
  4B 为 0.7648），E2E Boundary MAE 降至 0.4042s（较 8B 1.0694s 降 62.2%，95% CI [-0.965, -0.372]），Within ±0.50s 达 80.0%（+20.0pp vs 8B），
  下游后果混淆率降至 14.4%（较 8B 37.8% 降 2.6×，95% CI [-33.8%, -12.5%]），Mean tIoU 达 0.4969（5.55× vs 8B，较 SFT 显著提升）；
  去水印性能优于有水印（0.9833 vs 0.9666），M5 同分布去水印冻结集 MAE 0.0133s、下游混淆 0%。
・ 无双捷径真实烹饪集（Qualcomm Test）：4B 后训练模型在严格零捷径下显著超越 Qwen3-VL-8B 零样本——Balanced SFT 将 Outcome Macro-F1 由 8B 的
  0.4600 提至 0.6082（95% CI [+0.031, +0.267]），E2E MAE 由 21.27s 降至 13.17s（-38.1%），已检出失误 Det MAE 5.01s 显著击败全部盲猜基线
  （盲猜尾窗 9.29s、盲猜中位比例 5.63s），预测与真实时间相关系数 corr(t)=+0.850、corr(tail)=+0.809；GRPO+Zoom 将真实集 Success Specificity
  进一步推高至 73.5%（+14.3pp vs 8B），Within ±3s 较 8B 提升 2.3×–2.6×，Entity F1 提升 +27.8–30.6pp；交付实时视频时间轴归因 Demo。
```

---

## 二、高密度精简版（约 290 字，适合一页简历紧凑排版）

```markdown
TraceVLM｜程序性视频首次失误定位的多模态后训练（SFT + GRPO）            2026.07 - 2026.12
・ 防捷径双基准：构建去水印跨领域反事实集（M5/M6）与真实第一视角烹饪失误集 Qualcomm Ego-Mistake（39 视频 / 505 步，12 帧/片段，Video-ID 零重叠）；
  通过去水印交错时间锚点、成功时长匹配与 [10%, 90%] 宽随机截窗同时消除 OCR、时长（AUROC=0.4694）及尾窗定位捷径（盲猜尾窗 MAE=8.45s）。
・ 域随机化冷启动 + 4×4090 多模态 GRPO：针对 240 步 SFT 模板记忆致未见域 Recall 跌至 21.1%，提出域随机化 Balanced SFT（120 步）衔接自研 4 卡 DDP
  多模态 GRPO（Adapter-disabled 零显存参考 KL、G=4、含“下游后果混淆负惩罚”的五路可验证奖励）及长视频 Coarse-to-Fine 变焦推理。
・ 显著性结果（4B 超越 8B 零样本，5,000 次 Bootstrap 95% CI）：M6 未见域 Outcome F1 达 0.9833（8B 0.9578）、E2E MAE 0.4042s（-62.2% vs 8B）、
  下游混淆率降至 14.4%（37.8%→14.4%）、tIoU 达 0.4969（5.55× vs 8B）；无双捷径真实集 Outcome F1 由 8B 的 0.4600 提至 0.6082（GRPO 0.5908 / 特异度 73.5%），
  E2E MAE 由 21.27s 降至 13.17s，Det MAE 5.01s 击败全部盲猜基线（corr(t)=+0.850）。
```

---

## 三、面试加分项：如何把“三层防捷径自我审计”讲成顶级科研素养

如果面试官问**“你怎么确认模型是真的看懂了视频时序，而不是在利用数据集捷径？”**，你可以直接给出这三步实证闭环：
1. **第一层（OCR 捷径）**：合成视频原带底部 `t=X.XXXs` 渲染条，物理裁切 `y >= 282` 并改为帧间文本锚点后，去水印评测 `0.9833 / 0.4042s` 反而优于有水印 `0.9666 / 0.5944s`，证实零 OCR 依赖。
2. **第二层（时长判错捷径）**：真实烹饪失败步因包含纠错恢复，原始中位时长为成功步的 2.2 倍（52s vs 24s），按自然成功时长分布匹配后 `duration-only AUROC = 0.4694`（接近随机 0.50）。
3. **第三层（尾窗定位捷径）**：我在审计早期截窗策略时发现，若失败步固定按 `t_fb + Uniform(2.5, 8.5)` 截尾，不看画面用 `duration - 5.5s` 就能达到 `MAE = 1.50s / ≤3s = 100%`；因此我主动推翻旧切分，改为 **`[10%, 90%]` 宽随机位置截窗**，将盲猜尾窗 MAE 拉回 `8.45s`、盲猜中位比例 MAE `5.21s`，重训后 `Balanced SFT` 在严格无捷径真实集上仍以 `Det MAE = 5.01s` 击败全部盲猜基线（`corr(t)=+0.850`, `corr(tail)=+0.809`），`GRPO` 则进一步将真实集 Success Specificity 推升至 `73.5%` 并在 M6 未见域创下 `0.9833` Macro-F1 / `0.4042s` E2E MAE / `14.4%` 下游混淆的新纪录。

---

## 四、简历声明 → 仓库证据逐项溯源表（Resume Evidence Audit）

| 简历核心声明 | 仓库内可核验文件 |
| --- | --- |
| Qualcomm 39 视频 / 505 步零重叠划分 & 双盲防捷径审计（AUROC `0.4694`、盲猜尾窗 MAE `8.45s`） | `results/audits/qualcomm_double_shortcut_audit.json`, `scripts/build_qualcomm_dataset.py` |
| 物理去水印 + 帧间交错时间锚点 & 五路可验证奖励 | `src/tracevlm/contracts.py`, `scripts/build_synthetic_dataset.py`, `tests/test_contracts.py` |
| 4×4090 DDP 域随机化 SFT & Adapter-disabled KL 多模态 GRPO | `scripts/train_sft_light.py`, `scripts/train_grpo_ddp.py`, `results/training/*.jsonl` |
| 4B/8B 零样本、Heavy/Light/Balanced SFT、GRPO 与 Zoom-In 全量指标 | `results/summaries/*.json` |
| 盲猜基线对照（`corr(t)=+0.850`）与 5,000 次成对 Bootstrap 95% CI | `results/audits/paired_bootstrap_and_blind_audit.json`, `scripts/run_bootstrap_and_blind_audit.py` |
| 实时视频时间轴归因演示服务 | `demo/server.py`, `demo/index.html` |
