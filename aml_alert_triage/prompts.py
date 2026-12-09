"""The prompt a model sees for one case. Kept apart from the taskset so offline tools render the same text."""
from __future__ import annotations

import json

REPORTING_THRESHOLD_NGN = 5_000_000.0

TYPOLOGY_DESCRIPTIONS = {
    "STRUCTURING": "Several deposits each kept under the NGN 5,000,000 individual cash reporting threshold, "
                   "together well above it, to avoid the report.",
    "LAYERING": "A lump sum arrives and is forwarded almost in full within an hour or two, leaving a near-zero "
                "balance. The account is one hop in a chain.",
    "MULE": "A young account collects from many distinct counterparties and sends most of it straight back out.",
    "NONE": "Ordinary activity: salary, bills, transfers and spending, with no laundering pattern.",
}

INSTRUCTIONS = """You are triaging one account for a Nigerian bank's transaction-monitoring team.

Below is the account's activity over a review window. Decide whether it matches a money-laundering
typology the bank should alert on.

Typologies:
{typologies}

Choose one action:
- "alert": you are confident this matches a typology. An analyst will investigate.
- "clear": you are confident this is ordinary activity. Nobody will look at it again.
- "escalate": you are not confident either way. A person will review it. This costs analyst time,
  so use it for cases that are really uncertain.

Reply with one JSON object and nothing else:
{{"alert_probability": <number from 0 to 1>, "typology": "<STRUCTURING|LAYERING|MULE|NONE>", "action": "<alert|clear|escalate>"}}

"alert_probability" is your probability that the account matches any laundering typology. It is scored
for calibration, so 0.7 should mean you expect to be right about seven times in ten.

Account activity:
{state}"""


def state_of(row: dict, leak_names: bool = False) -> dict:
    """The case as the model sees it. leak_names=True restores the generator's original counterparty
    names, which give the label away; it exists only to measure that leak."""
    legs = [dict(leg) for leg in row["legs"]]
    if leak_names:
        for leg, original in zip(legs, row["original_counterparties"]):
            leg["counterparty"] = original
    return {
        "account_age_days": row["account_age_days"],
        "review_window_hours": row["review_window_hours"],
        "currency": "NGN",
        "individual_cash_reporting_threshold_ngn": REPORTING_THRESHOLD_NGN,
        "totals": row["totals"],
        "legs": legs,
    }


def render(row: dict, leak_names: bool = False) -> str:
    typologies = "\n".join(f"- {k}: {v}" for k, v in TYPOLOGY_DESCRIPTIONS.items())
    return INSTRUCTIONS.format(typologies=typologies, state=json.dumps(state_of(row, leak_names), indent=1))
