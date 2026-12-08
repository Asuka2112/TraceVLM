import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tracevlm"))
from contracts import compute_entity_f1, compute_tiou, compute_verifiable_reward, parse_tracevlm_output


def test_parse_and_reward_failure_first_divergence():
    sample = (
        "<think>Tracking bowl and milk across t=0.00s to t=3.50s, first divergence at 0.375s.</think>\n"
        "```json\n"
        '{"outcome": "failure", "first_failure_time": 0.375, "evidence_interval": [0.375, 0.875], '
        '"taxonomy": "visible_noncompletion", "involved_entities": ["bowl", "milk"], '
        '"explanation": "First failure at 0.375s."}\n'
        "```"
    )
    obj, has_think, valid = parse_tracevlm_output(sample)
    assert has_think and valid and obj["outcome"] == "failure"
    gt = {
        "outcome": "failure",
        "first_failure_time": 0.375,
        "evidence_interval": [0.375, 0.875],
        "first_divergence_interval": [0.0, 0.5],
        "downstream_consequence_interval": [1.5, 3.5],
        "taxonomy": "visible_noncompletion",
        "involved_entities": ["bowl", "milk"],
        "duration": 4.0,
        "is_real": False,
    }
    rew = compute_verifiable_reward(sample, gt)
    assert rew["r_format"] == 0.5
    assert rew["r_outcome"] == 1.5
    assert rew["r_anti_downstream"] == 0.5
    assert rew["total"] == 5.5


def test_anti_downstream_penalty():
    bad = (
        "<think>Confused by later alarm at 2.5s.</think>\n"
        "```json\n"
        '{"outcome": "failure", "first_failure_time": 2.5, "evidence_interval": [2.0, 3.0], '
        '"taxonomy": "visible_noncompletion", "involved_entities": ["bowl"], '
        '"explanation": "Alarm at 2.5s."}\n'
        "```"
    )
    gt = {
        "outcome": "failure",
        "first_failure_time": 0.375,
        "evidence_interval": [0.375, 0.875],
        "first_divergence_interval": [0.0, 0.5],
        "downstream_consequence_interval": [1.5, 3.5],
        "taxonomy": "visible_noncompletion",
        "involved_entities": ["bowl"],
        "duration": 4.0,
        "is_real": False,
    }
    rew = compute_verifiable_reward(bad, gt)
    assert rew["r_anti_downstream"] == -1.0


def test_tiou_and_entity_f1():
    assert abs(compute_tiou([1.0, 3.0], [2.0, 4.0]) - 1 / 3) < 1e-6
    assert compute_entity_f1(["baking tray", "eggs"], ["baking tray", "eggs"]) == 1.0
