"""AML alert triage: a synthetic, high-assurance evaluation for models and agents."""
try:  # the scoring and prompt modules work without verifiers installed
    from aml_alert_triage.taskset import AmlAlertTriageTaskset
    __all__ = ["AmlAlertTriageTaskset"]
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name not in ("verifiers", "verifiers.v1"):
        raise
    __all__ = []
