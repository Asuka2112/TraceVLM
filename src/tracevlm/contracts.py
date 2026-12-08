"""TraceVLM unified prompt, schema parser, and verifiable metrics/rewards."""
from __future__ import annotations
import json, math, re
from typing import Any, Dict, List, Optional, Tuple

TAXONOMY_CATEGORIES = (
    "none",
    "visible_noncompletion",
    "visible_wrong_entity_or_destination",
    "visible_sequence_violation",
    "visible_path_deviation",
    "visible_wrong_quantity_or_tool",
)

SYSTEM_PROMPT = (
    "You are TraceVLM, an expert procedural-video failure analyst. "
    "Given a procedural instruction and chronologically ordered video frames with their exact timestamps, "
    "determine whether the procedure succeeds or fails. If it fails, localize the EARLIEST observable "
    "instruction-breaking event (first divergence), explicitly distinguishing it from any later "
    "consequence or recovery.\n"
    "Always output a concise reasoning trace inside <think>...</think> followed by a single valid JSON "
    "object inside ```json ... ``` with exact keys:\n"
    '  "outcome": "success" or "failure",\n'
    '  "first_failure_time": float seconds (null if success),\n'
    '  "evidence_interval": [start_seconds, end_seconds] (earliest failure evidence if failure, completion evidence if success),\n'
    '  "taxonomy": one of ["none", "visible_noncompletion", "visible_wrong_entity_or_destination", "visible_sequence_violation", "visible_path_deviation", "visible_wrong_quantity_or_tool"],\n'
    '  "involved_entities": list of key task entity strings observed in the instruction/video,\n'
    '  "explanation": concise grounded explanation citing timestamps.\n'
)


def build_user_prompt(
    instruction: str,
    timestamps: List[float],
    duration: float,
    domain_hint: str = "procedural video",
    candidate_entities: Optional[List[str]] = None,
) -> str:
    frame_lines = "\n".join(
        f"Frame {i+1} (t={t:.2f}s): <image>" for i, t in enumerate(timestamps)
    )
    ent_line = ""
    if candidate_entities:
        ent_line = f"Relevant scene entities: {', '.join(candidate_entities)}.\n"
    return (
        f"Domain: {domain_hint}\n"
        f"Video duration: {duration:.2f}s\n"
        f"Instruction: {instruction}\n"
        f"{ent_line}"
        f"Sampled frames:\n{frame_lines}\n\n"
        "Analyze step-by-step inside <think>...</think>, then output the final JSON."
    )


def parse_tracevlm_output(text: str) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """Return (parsed_json_or_none, has_think, strict_schema_valid)."""
    if not isinstance(text, str):
        return None, False, False
    has_think = bool(re.search(r"<think>.*?</think>", text, re.DOTALL))
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = m.group(1) if m else None
    if raw is None:
        m2 = re.search(r"(\{[^{}]*\"outcome\"[^{}]*\})", text, re.DOTALL)
        if m2:
            raw = m2.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                raw = text[start : end + 1]
    if not raw:
        return None, has_think, False
    try:
        obj = json.loads(raw)
    except Exception:
        return None, has_think, False
    if not isinstance(obj, dict):
        return None, has_think, False

    outcome = obj.get("outcome")
    if outcome not in ("success", "failure"):
        return obj, has_think, False

    fft = obj.get("first_failure_time")
    ev = obj.get("evidence_interval")
    tax = obj.get("taxonomy")
    ents = obj.get("involved_entities")
    exp = obj.get("explanation")

    valid = True
    if outcome == "success":
        if fft is not None:
            valid = False
    else:
        if not isinstance(fft, (int, float)) or math.isnan(fft) or fft < 0:
            valid = False
    if not (isinstance(ev, list) and len(ev) == 2 and all(isinstance(x, (int, float)) for x in ev) and ev[0] <= ev[1]):
        valid = False
    if tax not in TAXONOMY_CATEGORIES:
        valid = False
    if not isinstance(ents, list) or not all(isinstance(x, str) for x in ents):
        valid = False
    if not isinstance(exp, str) or len(exp.strip()) < 3:
        valid = False
    return obj, has_think, valid


def compute_tiou(pred_iv: Optional[List[float]], gt_iv: Optional[List[float]]) -> float:
    if not pred_iv or not gt_iv or len(pred_iv) != 2 or len(gt_iv) != 2:
        return 0.0
    ps, pe = float(pred_iv[0]), float(pred_iv[1])
    gs, ge = float(gt_iv[0]), float(gt_iv[1])
    if pe < ps or ge < gs:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    if union <= 1e-6:
        return 1.0 if abs(ps - gs) <= 1e-6 else 0.0
    return inter / union


def compute_entity_f1(pred_ents: List[str], gt_ents: List[str]) -> float:
    if not gt_ents:
        return 1.0 if not pred_ents else 0.0
    if not pred_ents:
        return 0.0
    pset = {e.strip().lower() for e in pred_ents if isinstance(e, str) and e.strip()}
    gset = {e.strip().lower() for e in gt_ents if isinstance(e, str) and e.strip()}
    if not pset or not gset:
        return 0.0
    matched_p = sum(1 for p in pset if any(p == g or p in g or g in p for g in gset))
    matched_g = sum(1 for g in gset if any(p == g or p in g or g in p for p in pset))
    prec = matched_p / len(pset)
    rec = matched_g / len(gset)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def compute_verifiable_reward(text: str, gt: Dict[str, Any]) -> Dict[str, float]:
    """
    Five-component verifiable reward for TraceVLM GRPO:
      - r_format (max 0.5): <think> + strict JSON schema
      - r_outcome (max 1.5): outcome guard preventing classification collapse
      - r_temporal (max 2.0): Gaussian first-boundary + tIoU (or null boundary for success)
      - r_anti_downstream (-1.0 to +0.5): explicit penalty for confusing downstream consequence with first divergence
      - r_grounding (max 1.0): taxonomy + entity F1
    Total range: [-1.0, 5.5]
    """
    obj, has_think, strict_valid = parse_tracevlm_output(text)
    if obj is None:
        return {
            "total": 0.0,
            "r_format": 0.0,
            "r_outcome": 0.0,
            "r_temporal": 0.0,
            "r_anti_downstream": 0.0,
            "r_grounding": 0.0,
        }

    r_format = (0.2 if has_think else 0.0) + (0.3 if strict_valid else 0.05)

    gt_outcome = gt["outcome"]
    pred_outcome = obj.get("outcome")
    r_outcome = 1.5 if pred_outcome == gt_outcome else 0.0

    r_temporal = 0.0
    r_anti_downstream = 0.0
    r_grounding = 0.0

    is_real = bool(gt.get("is_real", False))
    dur = float(gt.get("duration", 4.0))

    if pred_outcome == gt_outcome:
        if gt_outcome == "success":
            fft = obj.get("first_failure_time")
            ev = obj.get("evidence_interval")
            r_temporal = 1.2 if fft is None else 0.0
            if isinstance(ev, list) and len(ev) == 2:
                gt_ev = gt.get("evidence_interval")
                r_temporal += 0.8 * compute_tiou(ev, gt_ev) if gt_ev else 0.8
            r_anti_downstream = 0.5 if fft is None else 0.0
            tax_ok = 1.0 if obj.get("taxonomy") == "none" else 0.0
            ent_f1 = compute_entity_f1(obj.get("involved_entities") or [], gt.get("involved_entities") or [])
            r_grounding = 0.5 * tax_ok + 0.5 * ent_f1
        else:
            fft = obj.get("first_failure_time")
            gt_fft = gt.get("first_failure_time")
            sigma = max(4.0, 0.15 * dur) if is_real else 0.5
            if isinstance(fft, (int, float)) and gt_fft is not None:
                err = abs(float(fft) - float(gt_fft))
                r_bound = math.exp(-err / sigma)
                r_tiou = compute_tiou(obj.get("evidence_interval"), gt.get("evidence_interval"))
                r_temporal = 1.3 * r_bound + 0.7 * r_tiou

                ds_iv = gt.get("downstream_consequence_interval")
                fd_iv = gt.get("first_divergence_interval") or gt.get("evidence_interval")
                if ds_iv and fd_iv:
                    in_fd = (fd_iv[0] - 0.125) <= float(fft) <= (fd_iv[1] + 0.125)
                    in_ds = ds_iv[0] <= float(fft) <= ds_iv[1]
                    if in_fd:
                        r_anti_downstream = 0.5
                    elif in_ds and not in_fd:
                        r_anti_downstream = -1.0
                    else:
                        r_anti_downstream = 0.0
                else:
                    if err <= max(3.5, 0.12 * dur):
                        r_anti_downstream = 0.5
                    elif float(fft) > float(gt_fft) + max(6.0, 0.25 * dur):
                        r_anti_downstream = -0.5
            tax_ok = 1.0 if obj.get("taxonomy") == gt.get("taxonomy") else 0.0
            ent_f1 = compute_entity_f1(obj.get("involved_entities") or [], gt.get("involved_entities") or [])
            r_grounding = 0.5 * tax_ok + 0.5 * ent_f1

    total = r_format + r_outcome + r_temporal + r_anti_downstream + r_grounding
    return {
        "total": float(total),
        "r_format": float(r_format),
        "r_outcome": float(r_outcome),
        "r_temporal": float(r_temporal),
        "r_anti_downstream": float(r_anti_downstream),
        "r_grounding": float(r_grounding),
    }
