from __future__ import annotations

from typing   import Annotated, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictBool, StringConstraints, validate_call


checked       = validate_call(config=ConfigDict(strict=True, arbitrary_types_allowed=True, defer_build=True, allow_inf_nan=False, hide_input_in_errors=True), validate_return=True)

Text          = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]

Identifier    = Union[int, Text]

Numbers       = Annotated[int, Field(gt=0)]

Outcome       = Literal["Improved", "Regressed", "Stable pass", "Stable fail", "Held"]

Variant       = Literal["Baseline", "Instruction", "Recorded"]

Format        = Literal["jsonl", "json", "csv"]

CriterionText = Union[Text, Annotated[list[Text], Field(min_length=1)], Annotated[dict[Text, Text], Field(min_length=1)]]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False, hide_input_in_errors=True)


class Task(Record):
    task_id: Identifier
    prompt: Text
    checks: Union[Text, Annotated[list[JsonValue], Field(min_length=1)], Annotated[dict[Text, JsonValue], Field(min_length=1)]]
    expected_output: Optional[JsonValue]


class Message(Record):
    role: Literal["system", "user"]
    content: Text


class Reply(Record):
    model: Text
    text: Text
    tokens: Optional[Annotated[int, Field(ge=0)]] = None
    cost: Optional[Annotated[float, Field(ge=0)]] = None


class Request(Record):
    model: Text
    messages: tuple[Message, ...]
    reply: Reply
    seconds: Annotated[float, Field(ge=0)]


class Decision(Record):
    passed: Optional[StrictBool]
    evidence: Text
    review: Optional[Request] = None

Decisions = Annotated[dict[Text, Decision], Field(min_length=1)]


class Answer(Record):
    session_id: Text
    task_id: Identifier
    repeat: Numbers
    variant: Variant
    output: Text
    checks: Decisions
    request: Optional[Request] = None


class Change(Record):
    task_id: Identifier
    repeat: Numbers
    check: Text
    before: Optional[StrictBool]
    after: Optional[StrictBool]
    outcome: Outcome


class Source(Record):
    location: Text
    sha256: Text
    fields: dict[str, Optional[Text]]
    file_format: Union[Format, Literal["huggingface"]]
    configuration: Optional[Text] = None
    split: Optional[Text] = None
    row_number: Optional[Annotated[int, Field(ge=0)]] = None


class Calibration(Record):
    true_pass: int
    false_fail: int
    false_pass: int
    true_fail: int
    held: int
    failure_recall: Optional[float]
    specificity: Optional[float]
    flag_precision: Optional[float]
    disagreements: list[Text]


class Summary(Record):
    tasks: int
    answers: int
    passed: int
    failed: int
    held: int
    model_calls: int
    tokens: Optional[int]
    cost: Optional[str]
    changes: dict[Outcome, int]
