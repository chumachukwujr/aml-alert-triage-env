"""Write a split as a supervised fine-tuning dataset (train by default).

Each row is one conversation: the prompt the environment shows (names neutralised, the honest
condition) and the reply a perfect triager would give. Train on the train split only. The eval
split can be written too, for a held-out validation loss; benchmark450 is refused, so a model
trained from these files has not seen the cases it is later scored on.

    python tools/build_sft.py outputs/sft/aml-triage-sft
    python tools/build_sft.py outputs/sft/aml-triage-sft-val eval

Limits worth knowing before reading a result trained on this file:
- The gold reply never escalates and always states probability 0 or 1, so this teaches the
  decision and the typology. It does not teach when to escalate, or calibrated doubt.
- Train and benchmark cases come from the same generator with different seeds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aml_alert_triage import scoring  # noqa: E402
from aml_alert_triage.prompts import render  # noqa: E402


def main(out_dir: str, split: str = "train") -> None:
    if split not in ("train", "eval"):
        raise SystemExit("split must be train or eval; the benchmark is never written as training data")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "aml_alert_triage" / "data" / f"{split}.jsonl"
    count = 0
    with (out / "train.jsonl").open("w") as handle:
        for line in source.read_text().splitlines():
            row = json.loads(line)
            assert row["split"] == split
            messages = [
                {"role": "user", "content": render(row, leak_names=False)},
                {"role": "assistant", "content": scoring.gold_reply(row["truth_typology"])},
            ]
            handle.write(json.dumps({"messages": messages}) + "\n")
            count += 1
    print(f"wrote {count} conversations to {out / 'train.jsonl'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/sft/aml-triage-sft", *sys.argv[2:3])
