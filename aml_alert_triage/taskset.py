"""AML alert triage as a verifiers (v1) taskset.

One task is one account's activity over a review window. The model replies with a probability, a
typology and an action (alert, clear or escalate). Scoring is deterministic and runs on the evaluator.

Written against the verifiers v1 interface as documented in docs/tasksets.md and
docs/building-environments.md (December 2026).
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from importlib.resources import files

import verifiers.v1 as vf

from aml_alert_triage import scoring
from aml_alert_triage.prompts import render

SPLITS = ("train", "eval", "benchmark450")


class AmlData(vf.TaskData):
    """One case. Everything except `prompt` stays on the evaluator and is never shown to the model."""

    truth_typology: str
    truth_alert: bool
    family: str
    rules_alerted: bool
    rules_typology: str
    rules_confidence: float


class AmlTaskConfig(vf.TaskConfig):
    """What each outcome is worth. Override with --env.taskset.task.escalation-credit and so on."""

    escalation_credit: float = 0.5
    false_alert: float = 0.0
    missed_case: float = 0.0


class AmlTask(vf.Task[AmlData, vf.State, AmlTaskConfig]):
    def _answer(self, trace: vf.Trace) -> scoring.Answer | None:
        return scoring.parse_answer(trace.last_reply)

    def _costs(self) -> scoring.Costs:
        return scoring.Costs(self.config.escalation_credit, self.config.false_alert, self.config.missed_case)

    @vf.reward(weight=0.5)
    async def decision(self, trace: vf.Trace) -> float:
        return scoring.decision_score(self._answer(trace), self.data.truth_alert, self._costs())

    @vf.reward(weight=0.25)
    async def typology(self, trace: vf.Trace) -> float:
        return scoring.typology_score(self._answer(trace), self.data.truth_typology)

    @vf.reward(weight=0.25)
    async def calibration(self, trace: vf.Trace) -> float:
        return scoring.calibration_score(self._answer(trace), self.data.truth_alert)

    @vf.metric
    async def diagnostics(self, trace: vf.Trace) -> dict[str, float]:
        answer = self._answer(trace)
        trace.info["answer"] = None if answer is None else {
            "alert_probability": answer.alert_probability, "typology": answer.typology, "action": answer.action}
        trace.info["family"] = self.data.family
        trace.info["truth"] = {"alert": self.data.truth_alert, "typology": self.data.truth_typology}
        return {
            "parsed": float(answer is not None),
            "escalated": float(answer is not None and answer.action == "escalate"),
            "alert_probability": answer.alert_probability if answer else 0.5,
        }

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The gold reply must score 1.0 on every reward, and an empty reply must score 0.0."""
        gold = scoring.parse_answer(scoring.gold_reply(self.data.truth_typology))
        full = (scoring.decision_score(gold, self.data.truth_alert, self._costs())
                + scoring.typology_score(gold, self.data.truth_typology)
                + scoring.calibration_score(gold, self.data.truth_alert))
        empty = scoring.decision_score(None, self.data.truth_alert, self._costs())
        return full == 3.0 and empty == 0.0


class AmlConfig(vf.TasksetConfig):
    split: str = "eval"
    families: list[str] = []      # empty means all: generated, weak_structuring, near_threshold_legit, small_mule
    leak_names: bool = False      # restore the generator's counterparty names, to measure the label leak
    task: AmlTaskConfig = AmlTaskConfig()


class AmlAlertTriageTaskset(vf.Taskset[AmlTask, AmlConfig]):
    def load(self) -> Iterator[AmlTask]:
        if self.config.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.config.split!r}")
        text = files("aml_alert_triage").joinpath("data", f"{self.config.split}.jsonl").read_text()
        for line in text.splitlines():
            row = json.loads(line)
            if self.config.families and row["family"] not in self.config.families:
                continue
            yield AmlTask(
                AmlData(
                    id=row["id"],
                    prompt=render(row, leak_names=self.config.leak_names),
                    truth_typology=row["truth_typology"],
                    truth_alert=row["truth_alert"],
                    family=row["family"],
                    rules_alerted=row["rules"]["alerted"],
                    rules_typology=row["rules"]["typology"],
                    rules_confidence=row["rules"]["confidence"],
                ),
                self.config.task,
            )
