from __future__ import annotations

from decimal import Decimal
from typing  import Optional

from .contracts import Answer, Calibration, Outcome, StrictBool, Text, checked


@checked
def total_cost(costs: list[Optional[float]]) -> Optional[str]:
    return str(sum(Decimal(str(cost)) for cost in costs)) if costs and None not in costs else None


@checked
def transition(before: Optional[StrictBool], after: Optional[StrictBool]) -> Outcome:
    if before is None or after is None:
        return "Held"

    if before == after:
        return "Stable pass" if after else "Stable fail"

    return "Improved" if after else "Regressed"


@checked
def calibrate(answers: list[Answer], check: Text, labels: dict[Text, StrictBool]) -> Calibration:
    relevant = {a.session_id: a.checks[check].passed for a in answers if check in a.checks}

    pairs = [(expected, relevant[key]) for key, expected in labels.items()]

    tp, ff, fp, tf = (pairs.count(pair) for pair in [(True, True), (True, False), (False, True), (False, False)])

    disagreements = [key for key, actual in relevant.items() if key in labels and labels[key] != actual]

    return Calibration(true_pass=tp, false_fail=ff, false_pass=fp, true_fail=tf, held=len(relevant) - tp - ff - fp - tf, failure_recall=tf / (tf + fp) if tf + fp else None, specificity=tp / (tp + ff) if tp + ff else None, flag_precision=tf / (tf + ff) if tf + ff else None, disagreements=disagreements)
