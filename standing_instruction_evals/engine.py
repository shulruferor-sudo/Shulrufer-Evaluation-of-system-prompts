from __future__ import annotations

from typing import Optional
from uuid   import uuid4

from pydantic import Field, TypeAdapter, field_validator

from .contracts import Answer, Decision, Decisions, Format, Identifier, Message, Numbers, Record, Source, Task, Text, Variant, checked
from .dataset   import index_rows, read_rows, read_tasks, value
from .hub       import HuggingFace
from .judges    import Grader, criteria, rubric_grader
from .models    import Chat, request
from .report    import Report


decision_schema = TypeAdapter(Decisions)


@checked
def score(grader: Grader, task: Task, output: Text, performer: Optional[str], requested_performer: Optional[str] = None) -> Decisions:
    judgments = decision_schema.validate_python(grader(task.model_copy(deep=True), output), strict=True)

    performers = {performer, requested_performer}

    for name, decision in judgments.items():
        review = decision.review

        if review and performers.intersection((review.model, review.reply.model)):
            judgments[name] = Decision(passed=None, evidence="Reviewer and answering model share an identity.", review=review)

    return judgments


@checked
def generate(task: Task, system_instruction: Text, chat: Chat, performer: Text, grader: Grader, repeat: Numbers, variant: Variant) -> Answer:
    question = Message(role="user", content=task.prompt)

    messages = (Message(role="system", content=system_instruction), question) if variant == "Instruction" else (question,)

    response = request(chat, performer, messages)

    checks = score(grader, task, response.reply.text, response.reply.model, performer)

    return Answer(session_id=uuid4().hex, task_id=task.task_id, repeat=repeat, variant=variant, output=response.reply.text, checks=checks, request=response)


class Study(Record):
    source: Source
    tasks: tuple[Task, ...] = Field(min_length=1)


    @field_validator("tasks")
    @staticmethod
    def unique_tasks(tasks: tuple[Task, ...]) -> tuple[Task, ...]:
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("Each task ID must identify one task in a study.")

        return tasks


    @checked
    def compare(self: Study, *, system_instruction: Text, chat: Chat, performer: Text, grader: Grader, repeats: Numbers = 1) -> Report:
        answers = []

        for task in self.tasks:
            for repeat in range(1, repeats + 1):
                order = ("Baseline", "Instruction") if repeat % 2 else ("Instruction", "Baseline")

                answers.extend(generate(task, system_instruction, chat, performer, grader, repeat, variant) for variant in order)

        return Report(source=self.source, tasks=self.tasks, system_instruction=system_instruction, answers=answers)


    @checked
    def compare_rubrics(self: Study, *, system_instruction: Text, chat: Chat, performer: Text, judge: Text, repeats: Numbers = 1) -> Report:
        if performer == judge:
            raise ValueError("The answering model and reviewer must have distinct identities.")

        self.review_count(repeats=repeats)

        return self.compare(system_instruction=system_instruction, chat=chat, performer=performer, grader=rubric_grader(chat, judge), repeats=repeats)


    @checked
    def review_count(self: Study, *, repeats: Numbers = 1) -> int:
        return 2 * repeats * sum(len(criteria(task)) for task in self.tasks)


    @checked
    def replay(self: Study, *, answers_location: Text, task_id_field: Text, answer_field: Text, grader: Grader, file_format: Format = "jsonl", answers_sha256: Optional[Text] = None) -> Report:
        rows, digest = read_rows(answers_location, file_format)

        if answers_sha256 is not None and answers_sha256 != digest:
            raise ValueError("The recorded answers differ from the expected file digest.")

        source = Source(location=answers_location, sha256=digest, fields=dict(task_id=task_id_field, answer=answer_field), file_format=file_format)

        indexed = index_rows(rows, task_id_field)

        outputs = {task.task_id: value(indexed[task.task_id], answer_field) for task in self.tasks}

        answers = []

        for task in self.tasks:
            output = outputs[task.task_id]

            judgments = score(grader, task, output, None)

            answers.append(Answer(session_id=uuid4().hex, task_id=task.task_id, repeat=1, variant="Recorded", output=output, checks=judgments))

        return Report(source=self.source, tasks=self.tasks, system_instruction=None, answers=answers, recorded_source=source)


class StandingInstructionEvaluation(HuggingFace):
    @staticmethod
    @checked
    def load(*, dataset_location: Text, task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text], file_format: Format = "jsonl", task_ids: Optional[tuple[Identifier, ...]] = None) -> Study:
        source, tasks = read_tasks(dataset_location, task_id_field, prompt_field, checks_field, expected_output_field, file_format, task_ids)

        return Study(source=source, tasks=tuple(tasks))
