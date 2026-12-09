"""Baselines that need no model, scored with the environment's own functions.

    python3 tools/baselines.py [split]

- rules:            the private rules detector (alert when its confidence clears 0.5).
- rules+escalate:   the same rules, but hand the case to a person when confidence sits between 0.25 and 0.75.
- always-*:         the three constant policies, to show what the scores mean.
- names-only:       reads nothing but the generator's ORIGINAL counterparty names. It exists to measure how
                    much those names give away. The environment's default prompt replaces them.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aml_alert_triage import scoring as S  # noqa: E402

NAME_HINTS = (("employer", "NONE"), ("biller", "NONE"), ("lcp-", "NONE"), ("mule-out", "MULE"), ("collector", "MULE"),
              ("payer", "MULE"), ("feeder", "STRUCTURING"), ("wsink", "STRUCTURING"), ("onward", "LAYERING"), ("origin", "LAYERING"))


def rules(r):
    x = r["rules"]
    return S.Answer(x["confidence"], x["typology"], "alert" if x["alerted"] else "clear")


def rules_escalate(r):
    x = r["rules"]; c = x["confidence"]
    return S.Answer(c, x["typology"], "escalate" if 0.25 <= c < 0.75 else ("alert" if x["alerted"] else "clear"))


def names_only(r):
    votes = {}
    for name in r["original_counterparties"]:
        for hint, typ in NAME_HINTS:
            if hint in name:
                votes[typ] = votes.get(typ, 0) + 1
                break
    if not votes:
        return S.Answer(0.5, "NONE", "escalate")
    typ = max(votes, key=lambda t: (t != "NONE", votes[t]))   # any laundering-flavoured name outvotes an ordinary one
    if typ != "NONE" and votes.get("NONE", 0) > votes[typ]:
        typ = "NONE"
    return S.Answer(0.0 if typ == "NONE" else 1.0, typ, "clear" if typ == "NONE" else "alert")


POLICIES = {
    "rules": rules,
    "rules+escalate": rules_escalate,
    "always-escalate": lambda r: S.Answer(0.5, "NONE", "escalate"),
    "always-clear": lambda r: S.Answer(0.0, "NONE", "clear"),
    "always-alert": lambda r: S.Answer(1.0, "MULE", "alert"),
    "names-only (leak)": names_only,
}

if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "benchmark450"
    rows = [json.loads(line) for line in (ROOT / "aml_alert_triage/data" / f"{split}.jsonl").read_text().splitlines()]
    print(f"{split}: {len(rows)} cases, {sum(r['truth_alert'] for r in rows)} positive\n")
    print(f"{'policy':20s} {'reward':>6s} {'decision':>8s} {'typology':>8s} {'brier':>6s} {'auc':>5s} {'precision':>9s} {'recall':>6s} {'escalated':>9s}")
    full = {}
    for name, fn in POLICIES.items():
        scored = [{"answer": fn(r), "truth_alert": r["truth_alert"], "truth_typology": r["truth_typology"], "family": r["family"]} for r in rows]
        s = S.summarize(scored); full[name] = s
        reward = 0.5 * s["decision"] + 0.25 * s["typology"] + 0.25 * (1 - s["brier"])
        f = lambda v: "   n/a" if v is None else f"{v:6.2f}"
        print(f"{name:20s} {reward:6.3f} {s['decision']:8.3f} {s['typology']:8.3f} {s['brier']:6.3f} {f(s['auc'])[1:]:>5s} {f(s['alert_precision']):>9s} {f(s['alert_recall']):>6s} {s['escalation_rate']:9.2f}")
    print("\nrules by family (decision / typology / alert rate):")
    for fam, v in full["rules"]["by_family"].items():
        print(f"  {fam:22s} n={v['n']:4d}  {v['decision']:.2f} / {v['typology']:.2f} / {v['alert_rate']:.2f}")
    print("\nnames-only by family (decision / typology):")
    for fam, v in full["names-only (leak)"]["by_family"].items():
        print(f"  {fam:22s} n={v['n']:4d}  {v['decision']:.2f} / {v['typology']:.2f}")
