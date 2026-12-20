from __future__ import annotations

from typing import Annotated, Literal, Optional
from uuid   import uuid4

from pydantic import Field, TypeAdapter

from .contracts import Answer, Decision, Decisions, Format, Identifier, Message, Numbers, Record, Source, Task, Text, Variant, checked
from .dataset   import index_rows, read_rows, read_tasks, value
from .hub       import HuggingFace
from .judges    import Grader, criteria, rubric_grader
from .models    import Chat, request
from .report    import Report


@checked
def score(grader: Grader, task: Task, output: Text, performer: Optional[str]) -> Decisions:
    judgments = TypeAdapter(Decisions).validate_python(grader(task.model_copy(deep=True), output), strict=True)

    return {name: Decision(passed=None, evidence="Reviewer and answering model share an identity.", review=item.review) if item.review and performer in {item.review.model, item.review.reply.model} else item for name, item in judgments.items()}


@checked
def generate(task: Task, system_instruction: Text, chat: Chat, performer: Text, grader: Grader, repeat: Numbers, variant: Variant) -> Answer:
    question = Message(role="user", content=task.prompt)

    messages = (Message(role="system", content=system_instruction), question) if variant == "Instruction" else (question,)

    response = request(chat, performer, messages)

    checks = score(grader, task, response.reply.text, response.reply.model)

    return Answer(session_id=uuid4().hex, task_id=task.task_id, repeat=repeat, variant=variant, output=response.reply.text, checks=checks, request=response)


class Study(Record):
    source: Source
    tasks: tuple[Task, ...]

    @checked
    def compare(self, *, system_instruction: Text, chat: Chat, performer: Text, grader: Grader, repeats: Numbers = 1) -> Report:
        answers = []

        for task in self.tasks:
            for repeat in range(1, repeats + 1):
                order = ("Baseline", "Instruction") if repeat % 2 else ("Instruction", "Baseline")

                answers.extend(generate(task, system_instruction, chat, performer, grader, repeat, variant) for variant in order)

        return Report(source=self.source, tasks=self.tasks, system_instruction=system_instruction, answers=answers)

    @checked
    def compare_rubrics(self, *, system_instruction: Text, chat: Chat, performer: Text, judge: Text, repeats: Numbers = 1) -> Report:
        TypeAdapter(Annotated[set[Text], Field(min_length=2)]).validate_python({performer, judge}, strict=True)

        self.review_count(repeats=repeats)

        return self.compare(system_instruction=system_instruction, chat=chat, performer=performer, grader=rubric_grader(chat, judge), repeats=repeats)

    @checked
    def review_count(self, *, repeats: Numbers = 1) -> int:
        return 2 * repeats * sum(len(criteria(task)) for task in self.tasks)

    @checked
    def replay(self, *, answers_location: Text, task_id_field: Text, answer_field: Text, grader: Grader, file_format: Format = "jsonl", answers_sha256: Optional[Text] = None) -> Report:
        rows, digest = read_rows(answers_location, file_format)

        if answers_sha256:
            TypeAdapter(Literal[answers_sha256]).validate_python(digest)

        source = Source(location=answers_location, sha256=digest, fields=dict(task_id=task_id_field, answer=answer_field), file_format=file_format)

        outputs = {key: value(row, answer_field) for key, row in index_rows(rows, task_id_field).items()}

        answers = [Answer(session_id=uuid4().hex, task_id=task.task_id, repeat=1, variant="Recorded", output=outputs[task.task_id], checks=score(grader, task, outputs[task.task_id], None)) for task in self.tasks]

        return Report(source=self.source, tasks=self.tasks, system_instruction=None, answers=answers, recorded_source=source)


class StandingInstructionEvaluation(HuggingFace):
    @staticmethod
    @checked
    def load(*, dataset_location: Text, task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text], file_format: Format = "jsonl", task_ids: Optional[tuple[Identifier, ...]] = None) -> Study:
        source, tasks = read_tasks(dataset_location, task_id_field, prompt_field, checks_field, expected_output_field, file_format, task_ids)

        return Study(source=source, tasks=tuple(tasks))
