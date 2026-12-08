"""ms-swift 4.3.2 verifiable reward plugins for TraceVLM Multimodal GRPO."""
from __future__ import annotations
import json
import sys
from typing import List

sys.path.insert(0, "src/tracevlm")
from contracts import compute_verifiable_reward
from swift.rewards import ORM, orms


def _extract_texts(completions) -> List[str]:
    texts = []
    for c in completions:
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list) and c and isinstance(c[0], dict):
            texts.append(str(c[0].get("content", "")))
        elif isinstance(c, dict):
            texts.append(str(c.get("content", "")))
        else:
            texts.append(str(c))
    return texts


def _eval_component(completions, gt_json_list, key: str) -> List[float]:
    texts = _extract_texts(completions)
    scores = []
    for txt, gj in zip(texts, gt_json_list):
        gt = json.loads(gj) if isinstance(gj, str) else gj
        res = compute_verifiable_reward(txt, gt)
        scores.append(float(res[key]))
    return scores


class TraceVLMFormatReward(ORM):
    def __call__(self, completions, gt_json, **kwargs) -> List[float]:
        return _eval_component(completions, gt_json, "r_format")


class TraceVLMOutcomeReward(ORM):
    def __call__(self, completions, gt_json, **kwargs) -> List[float]:
        return _eval_component(completions, gt_json, "r_outcome")


class TraceVLMTemporalReward(ORM):
    def __call__(self, completions, gt_json, **kwargs) -> List[float]:
        return _eval_component(completions, gt_json, "r_temporal")


class TraceVLMAntiDownstreamReward(ORM):
    def __call__(self, completions, gt_json, **kwargs) -> List[float]:
        return _eval_component(completions, gt_json, "r_anti_downstream")


class TraceVLMGroundingReward(ORM):
    def __call__(self, completions, gt_json, **kwargs) -> List[float]:
        return _eval_component(completions, gt_json, "r_grounding")


orms["tracevlm_format"] = TraceVLMFormatReward
orms["tracevlm_outcome"] = TraceVLMOutcomeReward
orms["tracevlm_temporal"] = TraceVLMTemporalReward
orms["tracevlm_anti_downstream"] = TraceVLMAntiDownstreamReward
orms["tracevlm_grounding"] = TraceVLMGroundingReward
