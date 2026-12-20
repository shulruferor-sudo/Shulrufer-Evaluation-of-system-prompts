from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from pathlib  import Path
from shutil   import which
from typing   import Annotated, Optional

from pydantic import Field

from .contracts import Decision, Decisions, Numbers, Task, Text, checked
from .engine    import StandingInstructionEvaluation, Study
from .judges    import Grader
from .models    import Chat
from .report    import Report


DATASET         = "https://huggingface.co/datasets/xlangai/DS-1000/resolve/5971d92ccc491efd513c72e5f80e1e97a07a269b/test.jsonl"

ANSWERS         = "https://raw.githubusercontent.com/xlang-ai/DS-1000/cddd24520f374c6cdf3497adf058467394f3cf0b/data/codex002-answers.jsonl"

TASK_DIGEST     = "57b93fbde78ba5d0cc622648b1f0770a29c8cede9ad50d6cfc2d6598f8140702"

ANSWER_DIGEST   = "65a83c18513c6d7db5de15b43ccf33323247523069990a57b4b0390439d4d737"

FAILURE_REASONS = {10: "The answer did not satisfy a source test.", 11: "A data type was incompatible with the requested operation.", 12: "The code requested a missing key.", 13: "The operation rejected a supplied value.", 14: "The code used an undefined name.", 15: "The code could not be parsed.", 16: "The object did not provide the requested attribute.", 17: "An index was out of range."}


@checked
def solution(text: Text) -> str:
    code = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)

    value = code[1] if code else text

    return value.partition("</code>")[0].removeprefix("<code>").partition("\nEND SOLUTION")[0].strip()


@checked
def native(context: Text, answer: Text) -> tuple[Optional[bool], Text]:
    if sys.platform != "linux" or not which("timeout"):
        return None, "Native grading needs Linux and GNU timeout."

    command = ["timeout", "-s", "KILL", "20", sys.executable, "-IB", str(Path(__file__).with_name("worker.py"))]

    limits = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    result = subprocess.run(command, input=json.dumps([context, solution(answer)]).encode(), cwd="/tmp", env=limits, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if result.returncode == 9:
        return True, "Passed the supplied tests."

    if result.returncode in FAILURE_REASONS:
        return False, FAILURE_REASONS[result.returncode]

    return None, f"No verified test result. Worker exit code {result.returncode}."


@checked
def verified_tasks(*, dataset_location: Text, task_ids: tuple[int, ...]) -> Study:
    study = StandingInstructionEvaluation.load(dataset_location=dataset_location, task_id_field="metadata.problem_id", prompt_field="prompt", checks_field="code_context", expected_output_field="reference_code", task_ids=task_ids)

    if study.source.sha256 != TASK_DIGEST:
        raise ValueError("The DS-1000 file differs from the pinned source.")

    return study


@checked
def load_pandas(*, dataset_location: Text, task_ids: tuple[Annotated[int, Field(ge=0, le=290)], ...]) -> Study:
    return verified_tasks(dataset_location=dataset_location, task_ids=task_ids)


@checked
def prepare(*, dataset_location: Text, task_ids: tuple[int, ...]) -> tuple[Study, Grader, dict[str, Decisions]]:
    return prepare_study(load_pandas(dataset_location=dataset_location, task_ids=task_ids))


@checked
def prepare_selection(study: Study) -> tuple[Study, Grader, dict[str, Decisions]]:
    original = verified_tasks(dataset_location=DATASET, task_ids=tuple(task.task_id for task in study.tasks))

    if original.tasks != study.tasks:
        raise ValueError("The selected task or its grading material differs from the pinned DS-1000 record.")

    return prepare_study(study)


@checked
def prepare_study(study: Study) -> tuple[Study, Grader, dict[str, Decisions]]:
    selected = {task.task_id: task for task in study.tasks}

    controls = {task.task_id: native(task.checks, task.expected_output) for task in study.tasks}

    references = {str(task_id): {"DS-1000": Decision(passed=passed, evidence=reason)} for task_id, (passed, reason) in controls.items()}


    @checked
    def grade(task: Task, output: Text) -> Decisions:
        if selected.get(task.task_id) != task:
            return {"DS-1000": Decision(passed=None, evidence="This task differs from the task used for the reference test.")}

        if controls[task.task_id][0] is not True:
            return {"DS-1000": Decision(passed=None, evidence="The reference solution could not pass in this runtime.")}

        passed, reason = native(task.checks, output)

        return {"DS-1000": Decision(passed=passed, evidence=reason)}

    return study, grade, references


@checked
def replay(*, dataset_location: Text, answers_location: Text, task_ids: tuple[int, ...]) -> Report:
    study, grade, references = prepare(dataset_location=dataset_location, task_ids=task_ids)

    result = study.replay(answers_location=answers_location, task_id_field="metadata.problem_id", answer_field="code", grader=grade, answers_sha256=ANSWER_DIGEST)

    result.controls.update(references)

    return result


@checked
def compare(*, dataset_location: Text, task_ids: tuple[int, ...], system_instruction: Text, chat: Chat, performer: Text, repeats: Numbers = 1) -> Report:
    study, grade, references = prepare(dataset_location=dataset_location, task_ids=task_ids)

    if not all(reference["DS-1000"].passed for reference in references.values()):
        raise ValueError("Every reference must pass its original tests before requesting model answers.")

    result = study.compare(system_instruction=system_instruction, chat=chat, performer=performer, grader=grade, repeats=repeats)

    result.controls.update(references)

    return result


@checked
def main() -> None:
    parser = argparse.ArgumentParser(description="Replay published DS-1000 answers under the original Pandas tests.")

    parser.add_argument("task_ids", nargs="+", type=int)

    parser.add_argument("--output", default="reports")

    arguments = parser.parse_args()

    report = replay(dataset_location=DATASET, answers_location=ANSWERS, task_ids=tuple(arguments.task_ids))

    report.save(arguments.output)


if __name__ == "__main__":
    main()
