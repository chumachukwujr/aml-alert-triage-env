"""Summarize a vf-run output folder: AUC, Brier, precision and recall, calibration bands, results by family.

    python3 tools/score_run.py /path/to/verifiers/outputs/aml-alert-triage--<model>--<harness>--<id>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from aml_alert_triage import scoring as S  # noqa: E402

run = pathlib.Path(sys.argv[1])
rows, failed = [], 0
for line in (run / "traces.jsonl").read_text().splitlines():
    rec = json.loads(line)
    data = rec["task"]["data"]
    trace = rec["traces"][0] if rec.get("traces") else None
    if trace is None or not rec.get("ok", False):
        failed += 1          # an infrastructure failure is not a wrong answer; it is reported, not scored
        continue
    rows.append({"answer": S.parse_answer(trace.get("last_reply")), "truth_alert": data["truth_alert"],
                 "truth_typology": data["truth_typology"], "family": data["family"]})
s = S.summarize(rows)
reward = 0.5 * s["decision"] + 0.25 * s["typology"] + 0.25 * (1 - s["brier"]) if rows else None
print(json.dumps({"run": run.name, "scored": len(rows), "failed_rollouts": failed, "mean_reward": reward, **s}, indent=2))
