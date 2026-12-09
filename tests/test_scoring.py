"""Run with:  python3 -m unittest discover -s tests   (no dependencies needed)"""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from aml_alert_triage import scoring as S  # noqa: E402
from aml_alert_triage.prompts import render  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent.parent / "aml_alert_triage" / "data"


def reply(p, typ, act):
    return json.dumps({"alert_probability": p, "typology": typ, "action": act})


class Parse(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(S.parse_answer(reply(0.8, "MULE", "alert")), S.Answer(0.8, "MULE", "alert"))

    def test_takes_last_object_after_reasoning(self):
        text = 'First guess {"alert_probability": 0.2, "typology": "NONE", "action": "clear"} but on reflection\n' + reply(0.9, "mule", "Alert")
        self.assertEqual(S.parse_answer(text), S.Answer(0.9, "MULE", "alert"))

    def test_rejects_bad_fields(self):
        for bad in ("", None, "no json here", reply(1.4, "MULE", "alert"), reply(0.5, "FRAUD", "alert"),
                    reply(0.5, "MULE", "ignore"), reply(True, "MULE", "alert"), '{"typology": "MULE", "action": "alert"}'):
            self.assertIsNone(S.parse_answer(bad), bad)


class PerCase(unittest.TestCase):
    def test_gold_scores_full_marks_for_every_typology(self):
        for typ in S.TYPOLOGIES:
            a = S.parse_answer(S.gold_reply(typ)); pos = typ != "NONE"
            self.assertEqual((S.decision_score(a, pos), S.typology_score(a, typ), S.calibration_score(a, pos)), (1.0, 1.0, 1.0))

    def test_unparsed_scores_zero_everywhere(self):
        self.assertEqual((S.decision_score(None, True), S.typology_score(None, "NONE"), S.calibration_score(None, False)), (0.0, 0.0, 0.0))

    def test_decision_matrix(self):
        alert, clear, esc = (S.Answer(0.5, "MULE", a) for a in ("alert", "clear", "escalate"))
        self.assertEqual([S.decision_score(alert, True), S.decision_score(alert, False)], [1.0, 0.0])
        self.assertEqual([S.decision_score(clear, True), S.decision_score(clear, False)], [0.0, 1.0])
        self.assertEqual([S.decision_score(esc, True), S.decision_score(esc, False)], [0.5, 0.5])

    def test_always_escalating_cannot_beat_a_competent_triager(self):
        # Escalating everything earns 0.5. Being right on more than half the cases must beat it.
        self.assertLess(S.Costs().escalation_credit, 1.0)
        self.assertGreater(S.Costs().escalation_credit, max(S.Costs().false_alert, S.Costs().missed_case))

    def test_calibration_rewards_honest_uncertainty(self):
        sure_wrong, unsure = S.Answer(1.0, "MULE", "alert"), S.Answer(0.5, "MULE", "escalate")
        self.assertEqual(S.calibration_score(sure_wrong, False), 0.0)
        self.assertEqual(S.calibration_score(unsure, False), 0.75)


class WholeRun(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(S.auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]), 1.0)
        self.assertEqual(S.auc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]), 0.0)
        self.assertEqual(S.auc([0.5, 0.5, 0.5, 0.5], [True, True, False, False]), 0.5)
        self.assertIsNone(S.auc([0.5], [True]))

    def test_summary_of_a_perfect_run(self):
        rows = [{"answer": S.parse_answer(S.gold_reply(t)), "truth_alert": t != "NONE", "truth_typology": t, "family": "generated"}
                for t in ("MULE", "NONE", "LAYERING", "NONE")]
        s = S.summarize(rows)
        self.assertEqual((s["decision"], s["typology"], s["brier"], s["auc"], s["alert_precision"], s["alert_recall"]), (1.0, 1.0, 0.0, 1.0, 1.0, 1.0))


class Data(unittest.TestCase):
    def rows(self, split):
        return [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()]

    def test_splits_do_not_share_a_case(self):
        fingerprints = {}
        for split in ("train", "eval", "benchmark450"):
            fingerprints[split] = {json.dumps([r["account_age_days"], r["legs"]], sort_keys=True) for r in self.rows(split)}
        self.assertFalse(fingerprints["train"] & fingerprints["eval"])
        self.assertFalse(fingerprints["train"] & fingerprints["benchmark450"])
        self.assertFalse(fingerprints["eval"] & fingerprints["benchmark450"])

    def test_default_prompt_carries_no_label_words(self):
        leaky = ("employer", "biller", "payer", "collector", "onward", "origin", "feeder", "sink", "mule-out", "lcp-")
        for split in ("eval", "benchmark450"):
            for r in self.rows(split):
                state = render(r).split("Account activity:")[1].lower()
                self.assertFalse([w for w in leaky if w in state], r["id"])
                self.assertNotIn(r["source_case_id"].lower(), state)

    def test_leak_switch_restores_the_original_names(self):
        r = next(x for x in self.rows("benchmark450") if x["family"] == "small_mule")
        self.assertIn("mule-out", render(r, leak_names=True))

    def test_benchmark_matches_the_october_figures(self):
        rows = self.rows("benchmark450")
        self.assertEqual((len(rows), sum(r["truth_alert"] for r in rows)), (450, 192))
        tp = sum(r["rules"]["alerted"] and r["truth_alert"] for r in rows)
        fp = sum(r["rules"]["alerted"] and not r["truth_alert"] for r in rows)
        self.assertEqual((round(tp / (tp + fp), 2), round(tp / 192, 2)), (0.97, 0.80))


if __name__ == "__main__":
    unittest.main()
