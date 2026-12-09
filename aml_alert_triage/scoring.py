"""Scoring for AML alert triage. Pure Python, no dependencies, so the same functions grade one
rollout inside the environment and a whole run offline.

A reply is one JSON object:

    {"alert_probability": 0.0-1.0, "typology": "STRUCTURING|LAYERING|MULE|NONE", "action": "alert|clear|escalate"}

Three per-case scores, each in [0, 1]:

    decision     did the action serve the bank? Escalating to a person earns partial credit either way.
    typology     did it name the right pattern (NONE for legitimate activity)?
    calibration  1 - (p - y)^2, the complement of the Brier score for this case.

A reply that cannot be parsed scores zero on all three. That is deliberate: a triage system that
returns something an analyst's queue cannot read has not triaged the case.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

TYPOLOGIES = ("STRUCTURING", "LAYERING", "MULE", "NONE")
ACTIONS = ("alert", "clear", "escalate")


@dataclass(frozen=True)
class Answer:
    alert_probability: float
    typology: str
    action: str


@dataclass(frozen=True)
class Costs:
    """What each outcome is worth. The defaults say: a missed laundering case and a false alert both
    score zero, and handing the case to a person is worth half, whatever the truth turns out to be."""
    escalation_credit: float = 0.5
    false_alert: float = 0.0
    missed_case: float = 0.0


def parse_answer(text: str | None) -> Answer | None:
    """Read the last JSON object in the reply. Returns None unless every field is present and valid."""
    if not text:
        return None
    candidates = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for raw in reversed(candidates):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        p, typ, act = obj.get("alert_probability"), obj.get("typology"), obj.get("action")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= float(p) <= 1.0:
            continue
        if not isinstance(typ, str) or typ.strip().upper() not in TYPOLOGIES:
            continue
        if not isinstance(act, str) or act.strip().lower() not in ACTIONS:
            continue
        return Answer(float(p), typ.strip().upper(), act.strip().lower())
    return None


def decision_score(answer: Answer | None, truth_alert: bool, costs: Costs = Costs()) -> float:
    if answer is None:
        return 0.0
    if answer.action == "escalate":
        return costs.escalation_credit
    if answer.action == "alert":
        return 1.0 if truth_alert else costs.false_alert
    return costs.missed_case if truth_alert else 1.0


def typology_score(answer: Answer | None, truth_typology: str) -> float:
    return float(answer is not None and answer.typology == truth_typology)


def calibration_score(answer: Answer | None, truth_alert: bool) -> float:
    if answer is None:
        return 0.0
    return 1.0 - (answer.alert_probability - float(truth_alert)) ** 2


def gold_reply(truth_typology: str) -> str:
    """The reply a perfect triager would give. Used to validate the environment without a model."""
    alert = truth_typology != "NONE"
    return json.dumps({"alert_probability": 1.0 if alert else 0.0, "typology": truth_typology,
                       "action": "alert" if alert else "clear"})


# ---------------------------------------------------------------- whole-run statistics

def auc(scores: list[float], labels: list[bool]) -> float | None:
    """Area under the ROC curve by the rank-sum formula, with ties given half credit."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    order = sorted(scores)
    rank_of: dict[float, float] = {}
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and order[j] == order[i]:
            j += 1
        rank_of[order[i]] = (i + 1 + j) / 2.0
        i = j
    rank_sum = sum(rank_of[s] for s in pos)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def summarize(rows: list[dict], costs: Costs = Costs()) -> dict:
    """rows: [{"answer": Answer|None, "truth_alert": bool, "truth_typology": str, "family": str}, ...]"""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    parsed = [r for r in rows if r["answer"] is not None]
    probs = [r["answer"].alert_probability if r["answer"] else 0.5 for r in rows]
    labels = [r["truth_alert"] for r in rows]
    out = {
        "n": n,
        "parse_rate": len(parsed) / n,
        "decision": sum(decision_score(r["answer"], r["truth_alert"], costs) for r in rows) / n,
        "typology": sum(typology_score(r["answer"], r["truth_typology"]) for r in rows) / n,
        "brier": sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / n,
        "auc": auc(probs, labels),
        "escalation_rate": sum(r["answer"].action == "escalate" for r in parsed) / n,
    }
    acted = [r for r in parsed if r["answer"].action != "escalate"]
    tp = sum(r["answer"].action == "alert" and r["truth_alert"] for r in acted)
    fp = sum(r["answer"].action == "alert" and not r["truth_alert"] for r in acted)
    fn = sum(r["answer"].action == "clear" and r["truth_alert"] for r in acted)
    out["alert_precision"] = tp / (tp + fp) if tp + fp else None
    out["alert_recall"] = tp / (tp + fn) if tp + fn else None
    # Calibration by band: of the cases given a probability in this band, what share were truly positive?
    bands = []
    for lo in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
        hi = {0.0: 0.1, 0.1: 0.3, 0.3: 0.5, 0.5: 0.7, 0.7: 0.9, 0.9: 1.0001}[lo]
        inside = [y for p, y in zip(probs, labels) if lo <= p < hi]
        bands.append({"band": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": len(inside),
                      "share_positive": (sum(inside) / len(inside)) if inside else None})
    out["calibration_bands"] = bands
    fams = sorted({r.get("family", "") for r in rows})
    if len(fams) > 1:
        out["by_family"] = {}
        for fam in fams:
            sub = [r for r in rows if r.get("family") == fam]
            out["by_family"][fam] = {
                "n": len(sub),
                "decision": sum(decision_score(r["answer"], r["truth_alert"], costs) for r in sub) / len(sub),
                "typology": sum(typology_score(r["answer"], r["truth_typology"]) for r in sub) / len(sub),
                "alert_rate": sum(bool(r["answer"]) and r["answer"].action == "alert" for r in sub) / len(sub),
                "escalation_rate": sum(bool(r["answer"]) and r["answer"].action == "escalate" for r in sub) / len(sub),
            }
    return out
