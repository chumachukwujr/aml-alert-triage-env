"""Export synthetic AML cases to JSONL for the aml-alert-triage environment.

Run from the repo root with Python 3.10+:

    python3 tools/build_data.py            # writes aml_alert_triage/data/*.jsonl

It imports the case generator and the rules detector from a local clone of a private repository
(set GENERATOR_REPO to its path; it is required). Neither is shipped here: this repo publishes exported synthetic cases only.

Three splits, disjoint by seed:

    train         3,000 generated cases + 3 x 300 borderline cases      seeds 31, 4242
    eval            600 generated cases + 3 x 100 borderline cases      seeds 5150, 9191
    benchmark450  the 4 October 2026 test set: 300 generated + 150 hand-built borderline cases (seeds 20260720, 777)

Every case is written twice over: with neutral counterparty names (the default prompt) and with the
generator's original names kept in a private field. The original names leak the label ("employer-12",
"collector-7-0", "onward-3-1"), which the October test passed to the models. Keeping both lets the leak
be measured.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ["GENERATOR_REPO"])  # path to a local clone of the private generator
from api.app.services.aml import detector as D  # noqa: E402
from api.app.services.aml import typologies as T  # noqa: E402

RULES_VERSION = "rules-typology-v1"   # public label for the private rules detector
TH = T.REPORTING_THRESHOLD_NGN
OUT = ROOT / "aml_alert_triage" / "data"


def mk(case_id, subj_age, window_h, legs, typ):
    return T.AmlCase(
        case_id=case_id, subject_account_id="acct-" + case_id, subject_account_age_days=subj_age, window_hours=window_h,
        legs=tuple(T.AmlLeg(leg_id=f"{case_id}-{i}", minute=m, direction=d, counterparty_id=cp, counterparty_age_days=cpa,
                            amount_ngn=amt) for i, (m, d, cp, cpa, amt) in enumerate(legs)),
        typology=typ)


def borderline(rng: random.Random, n: int, tag: str, widen: bool):
    """Three borderline families. With widen=False and rng seeded 777 this reproduces the 4 October cases
    exactly (same draws in the same order). widen=True varies the parameters for train and eval."""
    lo_s, hi_s = (0.50, 0.78) if widen else (0.55, 0.74)       # weak structuring: share of the threshold per deposit
    lo_n, hi_n = (0.76, 0.97) if widen else (0.80, 0.94)       # legit near-threshold inflow
    lo_m, hi_m = (0.55, 0.80) if widen else (0.60, 0.75)       # small mule: share sent back out
    out = []
    for k in range(n):   # weak structuring: 3 to 4 deposits below the rules' floor, same hand, then consolidation out
        cnt = rng.randint(3, 5 if widen else 4); legs = []; t = 0
        for j in range(cnt):
            t += rng.randint(30, 240)
            legs.append((t, "IN", f"wfeeder-{k}-{j % 2}", rng.randint(200, 2000), rng.uniform(lo_s, hi_s) * TH))
        legs.append((t + rng.randint(60, 600), "OUT", "wsink-" + str(k), rng.randint(100, 3000),
                     sum(leg[4] for leg in legs) * rng.uniform(0.85, 0.98)))
        out.append(("weak_structuring", mk(f"{tag}S-{k:03d}", rng.randint(300, 3000), rng.randint(24, 72), legs, T.Typology.STRUCTURING)))
    for k in range(n):   # legitimate, with one or two large inflows that happen to sit near the threshold
        legs = []; t = 0
        for j in range(rng.randint(5, 9)):
            t += rng.randint(60, 900); d = "IN" if rng.random() < 0.45 else "OUT"
            legs.append((t, d, f"lcp-{k}-{rng.randint(0, 6)}", rng.randint(400, 4000), rng.uniform(15_000, 900_000)))
        for j in range(rng.randint(1, 2)):
            legs.append((rng.randint(60, 3000), "IN", f"employer-{k}", rng.randint(1500, 5000), rng.uniform(lo_n, hi_n) * TH))
        legs.sort()
        out.append(("near_threshold_legit", mk(f"{tag}N-{k:03d}", rng.randint(400, 4000), rng.randint(48, 168), legs, T.Typology.NONE)))
    for k in range(n):   # small mule: young account, a few payers, most sent back out, under the materiality floor
        legs = []; t = 0; tot = 0
        for j in range(rng.randint(4, 6 if widen else 5)):
            t += rng.randint(20, 300); a = rng.uniform(80_000, 350_000); tot += a
            legs.append((t, "IN", f"payer-{k}-{j}", rng.randint(30, 900), a))
        legs.append((t + rng.randint(15, 180), "OUT", "mule-out-" + str(k), rng.randint(10, 400), tot * rng.uniform(lo_m, hi_m)))
        out.append(("small_mule", mk(f"{tag}M-{k:03d}", rng.randint(5, 40), rng.randint(6, 24), legs, T.Typology.MULE)))
    return out


def export(split: str, family: str, c) -> dict:
    """One JSON row. Counterparties get neutral names in a per-case shuffled order, so neither the name
    nor its number says anything about the label. Distinctness is preserved, because fan-in is a signal."""
    key = hashlib.sha256(f"{split}|{c.case_id}".encode()).hexdigest()
    names = sorted({leg.counterparty_id for leg in c.legs})
    random.Random(int(key[:12], 16)).shuffle(names)
    neutral = {n: f"cp-{i + 1:02d}" for i, n in enumerate(names)}
    legs = sorted(c.legs, key=lambda leg: (leg.minute, leg.leg_id))
    ins = [leg for leg in legs if leg.direction == "IN"]; outs = [leg for leg in legs if leg.direction == "OUT"]
    alert = D.detect(c)
    return {
        "id": f"{split}-{key[:10]}",
        "split": split,
        "family": family,
        "truth_typology": c.typology.value,
        "truth_alert": c.typology != T.Typology.NONE,
        "rules": {"alerted": alert.alerted, "typology": alert.matched_typology or "NONE", "confidence": alert.confidence,
                  "model_version": RULES_VERSION},
        "account_age_days": c.subject_account_age_days,
        "review_window_hours": c.window_hours,
        "totals": {"inbound_count": len(ins), "outbound_count": len(outs),
                   "inbound_ngn": round(sum(leg.amount_ngn for leg in ins), 2),
                   "outbound_ngn": round(sum(leg.amount_ngn for leg in outs), 2)},
        "legs": [{"minute": leg.minute, "direction": leg.direction, "counterparty": neutral[leg.counterparty_id],
                  "counterparty_age_days": leg.counterparty_age_days, "amount_ngn": round(leg.amount_ngn, 2)} for leg in legs],
        # Private: the generator's own names, which leak the label. Never shown unless leak_names is switched on.
        "original_counterparties": [leg.counterparty_id for leg in legs],
        "source_case_id": c.case_id,
    }


def build(split, corpus_n, corpus_seed, hard_n, hard_seed, widen):
    rows = [export(split, "generated", c) for c in T.generate_corpus(corpus_n, seed=corpus_seed)]
    rows += [export(split, fam, c) for fam, c in borderline(random.Random(hard_seed), hard_n, split[:1].upper(), widen)]
    random.Random(corpus_seed).shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    pos = sum(r["truth_alert"] for r in rows)
    print(f"{split:13s} {len(rows):5d} cases, {pos} positive; rules alert on {sum(r['rules']['alerted'] for r in rows)}")
    return rows


if __name__ == "__main__":
    build("train", 3000, 31, 300, 4242, widen=True)
    build("eval", 600, 5150, 100, 9191, widen=True)
    build("benchmark450", 300, 20260720, 50, 777, widen=False)
    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "generator": "private synthetic case generator (not shipped)",
        "rules_baseline": RULES_VERSION,
        "reporting_threshold_ngn": TH,
        "reporting_threshold_citation": T.REPORTING_THRESHOLD_CITATION,
        "splits": {"train": {"corpus_seed": 31, "borderline_seed": 4242}, "eval": {"corpus_seed": 5150, "borderline_seed": 9191},
                   "benchmark450": {"corpus_seed": 20260720, "borderline_seed": 777, "note": "the 4 October 2026 test set"}},
        "synthetic": True,
    }, indent=2))
