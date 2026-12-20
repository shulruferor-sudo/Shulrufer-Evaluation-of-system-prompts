from __future__ import annotations

from collections import Counter
from decimal     import Decimal
from typing      import Optional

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
    decisions = {answer.session_id: answer.checks[check].passed for answer in answers if check in answer.checks}

    counts = Counter((expected, decisions[session]) for session, expected in labels.items())

    true_pass  = counts[True, True]

    false_fail = counts[True, False]

    false_pass = counts[False, True]

    true_fail  = counts[False, False]

    held = len(decisions) - true_pass - false_fail - false_pass - true_fail

    disagreements = [session for session, verdict in decisions.items() if verdict is not None and session in labels and labels[session] != verdict]

    failure_recall = true_fail / (true_fail + false_pass) if true_fail + false_pass else None

    specificity = true_pass / (true_pass + false_fail) if true_pass + false_fail else None

    flag_precision = true_fail / (true_fail + false_fail) if true_fail + false_fail else None

    return Calibration(true_pass=true_pass, false_fail=false_fail, false_pass=false_pass, true_fail=true_fail, held=held, failure_recall=failure_recall, specificity=specificity, flag_precision=flag_precision, disagreements=disagreements)
