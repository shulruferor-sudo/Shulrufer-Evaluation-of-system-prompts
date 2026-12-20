from __future__ import annotations

import json
import re
import subprocess
import sys

from pathlib  import Path
from typing   import Annotated, Literal, Optional

from pydantic import Field, TypeAdapter

from .contracts import Decision, Decisions, Task, Text, checked
from .engine    import StandingInstructionEvaluation, Study
from .judges    import Grader
from .models    import Chat
from .report    import Report


DATASET = "https://huggingface.co/datasets/xlangai/DS-1000/resolve/5971d92ccc491efd513c72e5f80e1e97a07a269b/test.jsonl"
ANSWERS = "https://raw.githubusercontent.com/xlang-ai/DS-1000/cddd24520f374c6cdf3497adf058467394f3cf0b/data/codex002-answers.jsonl"
TASK_DIGEST = "57b93fbde78ba5d0cc622648b1f0770a29c8cede9ad50d6cfc2d6598f8140702"
ANSWER_DIGEST = "65a83c18513c6d7db5de15b43ccf33323247523069990a57b4b0390439d4d737"


@checked
def solution(text: Text) -> str:
    code = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)

    value = code[1] if code else text

    return value.partition("</code>")[0].removeprefix("<code>").partition("\nEND SOLUTION")[0].strip()


@checked
def native(context: Text, answer: Text) -> tuple[Optional[bool], Text]:
    command = ["timeout", "-s", "KILL", "20", sys.executable, "-IB", str(Path(__file__).with_name("worker.py"))]

    limits = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

    result = subprocess.run(command, check=False, input=json.dumps([context, solution(answer)]).encode(), cwd="/tmp", env=limits, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    verdicts = {
        9: (True, "Passed the supplied tests."),
        10: (False, "The answer did not satisfy a source test."),
        11: (False, "A data type was incompatible with the requested operation."),
        12: (False, "The code requested a missing key."),
        13: (False, "The operation rejected a supplied value."),
        14: (False, "The code used an undefined name."),
        15: (False, "The code could not be parsed."),
        16: (False, "The object did not provide the requested attribute."),
        17: (False, "An index was out of range."),
    }

    return verdicts.get(result.returncode, (None, f"No verified test result. Worker exit code {result.returncode}."))


@checked
def verified_tasks(*, dataset_location: Text, task_ids: tuple[int, ...]) -> Study:
    study = StandingInstructionEvaluation.load(dataset_location=dataset_location, task_id_field="metadata.problem_id", prompt_field="prompt", checks_field="code_context", expected_output_field="reference_code", task_ids=task_ids)

    TypeAdapter(Literal[TASK_DIGEST]).validate_python(study.source.sha256)

    return study


@checked
def load_pandas(*, dataset_location: Text, task_ids: tuple[int, ...]) -> Study:
    TypeAdapter(tuple[Annotated[int, Field(ge=0, le=290)], ...]).validate_python(task_ids, strict=True)

    study = verified_tasks(dataset_location=dataset_location, task_ids=task_ids)

    return study


@checked
def prepare(*, dataset_location: Text, task_ids: tuple[int, ...]) -> tuple[Study, Grader, dict[str, Decisions]]:
    return prepare_study(load_pandas(dataset_location=dataset_location, task_ids=task_ids))


@checked
def prepare_selection(study: Study) -> tuple[Study, Grader, dict[str, Decisions]]:
    original = verified_tasks(dataset_location=DATASET, task_ids=tuple(task.task_id for task in study.tasks))

    TypeAdapter(Literal[True]).validate_python(original.tasks == study.tasks)

    return prepare_study(study)


@checked
def prepare_study(study: Study) -> tuple[Study, Grader, dict[str, Decisions]]:
    controls = {task.task_id: native(task.checks, task.expected_output) for task in study.tasks}

    @checked
    def grade(task: Task, output: Text) -> Decisions:
        passed, reason = native(task.checks, output) if controls[task.task_id][0] is True else (None, "The reference solution could not pass in this runtime.")

        return {"DS-1000": Decision(passed=passed, evidence=reason)}

    references = {str(key): {"DS-1000": Decision(passed=passed, evidence=reason)} for key, (passed, reason) in controls.items()}

    return study, grade, references


@checked
def replay(*, dataset_location: Text, answers_location: Text, task_ids: tuple[int, ...]) -> Report:
    study, grade, references = prepare(dataset_location=dataset_location, task_ids=task_ids)

    result = study.replay(answers_location=answers_location, task_id_field="metadata.problem_id", answer_field="code", grader=grade, answers_sha256=ANSWER_DIGEST)

    result.controls.update(references)

    return result


@checked
def compare(*, dataset_location: Text, task_ids: tuple[int, ...], system_instruction: Text, chat: Chat, performer: Text, repeats: int = 1) -> Report:
    study, grade, references = prepare(dataset_location=dataset_location, task_ids=task_ids)

    TypeAdapter(list[Literal[True]]).validate_python([item["DS-1000"].passed for item in references.values()])

    result = study.compare(system_instruction=system_instruction, chat=chat, performer=performer, grader=grade, repeats=repeats)

    result.controls.update(references)

    return result
