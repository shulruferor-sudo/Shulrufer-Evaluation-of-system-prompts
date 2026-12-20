from __future__ import annotations

from collections        import Counter
from contextlib         import suppress
from datetime           import UTC, datetime
from hashlib            import sha256
from html               import escape
from importlib.metadata import PackageNotFoundError, version
from json               import dumps
from pathlib            import Path
from platform           import python_version
from typing             import Optional
from uuid               import uuid4

from pydantic import Field, StrictBool

from .contracts import Answer, Calibration, Change, Decision, Record, Request, Source, Summary, Task, Text, checked
from .metrics   import calibrate, total_cost, transition


@checked
def runtime() -> dict[str, str]:
    versions = {"python": python_version()}

    for package in ("datasets", "huggingface-hub", "scipy", "pandas", "numpy", "pyseccomp", "pydantic", "requests", "standing-instruction-evals"):
        with suppress(PackageNotFoundError):
            versions[package] = version(package)

    return versions


@checked
def verdict(decision: Optional[Decision]) -> str:
    return {True: "Pass", False: "Fail", None: "Held"}[decision.passed] if decision else "Held"


@checked
def detail(label: str, text: str) -> str:
    return f"<details><summary>{escape(label)}</summary><pre>{escape(text)}</pre></details>"


def model_identity(request: Optional[Request]) -> Optional[tuple[str, str]]:
    return (request.model, request.reply.model) if request else None


@checked
def compare_check(left: Optional[Answer], right: Optional[Answer], name: Text) -> Change:
    answer = left or right

    if answer is None:
        raise ValueError("A comparison requires at least one answer.")

    before = left.checks.get(name) if left else None

    after = right.checks.get(name) if right else None

    baseline = before.passed if before else None

    instruction = after.passed if after else None

    outcome = "Held"

    if left and right and left.request and right.request and before and after:
        same_task = left.task_id == right.task_id and left.repeat == right.repeat and left.variant == "Baseline" and right.variant == "Instruction"

        same_performer = model_identity(left.request) == model_identity(right.request)

        same_reviewer = model_identity(before.review) == model_identity(after.review)

        if same_task and same_performer and same_reviewer:
            outcome = transition(baseline, instruction)

    return Change(task_id=answer.task_id, repeat=answer.repeat, check=name, before=baseline, after=instruction, outcome=outcome)


def summarize(task_count: int, answers: list[Answer], changes: list[Change]) -> Summary:
    results = Counter(decision.passed for answer in answers for decision in answer.checks.values())

    calls = [answer.request for answer in answers if answer.request]

    calls.extend(decision.review for answer in answers for decision in answer.checks.values() if decision.review)

    tokens = [call.reply.tokens for call in calls]

    total_tokens = sum(tokens) if tokens and None not in tokens else None

    cost = total_cost([call.reply.cost for call in calls])

    return Summary(tasks=task_count, answers=len(answers), passed=results[True], failed=results[False], held=results[None], model_calls=len(calls), tokens=total_tokens, cost=cost, changes=dict(Counter(change.outcome for change in changes)))


class Report(Record):
    source: Source
    tasks: tuple[Task, ...]
    system_instruction: Optional[Text]
    answers: list[Answer]
    recorded_source: Optional[Source] = None
    run_id: Text = Field(default_factory=lambda: uuid4().hex)
    created: datetime = Field(default_factory=lambda: datetime.now(UTC))
    versions: dict[str, str] = Field(default_factory=runtime)
    controls: dict[str, dict[str, Decision]] = Field(default_factory=dict)
    labels: dict[Text, dict[Text, StrictBool]] = Field(default_factory=dict)


    @checked
    def pairs(self: Report, check: Optional[Text] = None) -> list[Change]:
        groups = {}

        for answer in self.answers:
            if answer.variant == "Recorded":
                continue

            variants = groups.setdefault((answer.task_id, answer.repeat), {})

            if answer.variant in variants:
                raise ValueError("A task and repeat can have only one answer per variant.")

            variants[answer.variant] = answer

        changes = []

        for variants in groups.values():
            baseline = variants.get("Baseline")

            instruction = variants.get("Instruction")

            checks = dict.fromkeys(name for answer in (baseline, instruction) if answer for name in answer.checks)

            changes.extend(compare_check(baseline, instruction, name) for name in checks if check is None or name == check)

        return changes


    @checked
    def label(self: Report, check: Text, labels: dict[Text, StrictBool]) -> Calibration:
        counts = calibrate(self.answers, check, labels)

        self.labels[check] = dict(labels)

        return counts


    @checked
    def summary(self: Report) -> Summary:
        return summarize(len(self.tasks), self.answers, self.pairs())


    @checked
    def save(self: Report, directory: str = "reports") -> Path:
        path = Path(directory) / self.run_id

        changes = self.pairs()

        summary = summarize(len(self.tasks), self.answers, changes)

        calibration = {name: calibrate(self.answers, name, labels).model_dump() for name, labels in self.labels.items()}

        digest = sha256(self.system_instruction.encode()).hexdigest() if self.system_instruction else None

        data = dict(**self.model_dump(mode="json"), summary=summary.model_dump(), pairs=[change.model_dump() for change in changes], calibration=calibration, instruction_sha256=digest)

        document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Evaluation results</title><body>' + self.render(summary, changes) + "</body></html>"

        path.mkdir(parents=True, exist_ok=True)

        (path / "run.json").write_text(dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

        (path / "report.html").write_text(document, encoding="utf-8")

        return path


    @checked
    def to_html(self: Report) -> str:
        changes = self.pairs()

        return self.render(summarize(len(self.tasks), self.answers, changes), changes)


    _repr_html_ = to_html


    @checked
    def render(self: Report, stats: Summary, changes: list[Change]) -> str:
        questions = {task.task_id: task for task in self.tasks}

        title = "What changed with the instruction?" if self.system_instruction else "How did the recorded answers perform?"

        style = """<style>.evaluation{font:16px/1.55 system-ui,sans-serif;color:#153442;background:white;padding:18px;max-width:980px;margin:auto;overflow:auto}.evaluation h2,.evaluation h3{color:#153442}.evaluation h2{margin:0}.evaluation table{border-collapse:collapse;width:100%}.evaluation th,.evaluation td{text-align:left;border-bottom:1px solid #ccd9df;padding:9px;font-size:15px;overflow-wrap:anywhere}.evaluation th{background:#e8f2ef}.evaluation summary{cursor:pointer;font-weight:600}.evaluation details{padding:9px;border-bottom:1px solid #d7e1e4}.evaluation pre{color:#163240;background:#f1f6f8;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px}.evaluation p{font-size:16px}</style>"""

        sections = [style, f'<main class="evaluation"><h2>{title}</h2><p>{stats.tasks} tasks · {stats.answers} answers · {stats.model_calls} model calls</p>']

        if self.system_instruction:
            sections.append(detail("System instruction", self.system_instruction))

            sections.append("<p>Each row compares the same check on the same task. Held means the comparison could not be established.</p><table><tr><th>Task</th><th>Run</th><th>Check</th><th>Without</th><th>With</th><th>Change</th></tr>")

            labels = {True: "Pass", False: "Fail", None: "Held"}

            sections.extend(f"<tr><td>{escape(str(change.task_id))}</td><td>{change.repeat}</td><td>{escape(change.check)}</td><td>{labels[change.before]}</td><td>{labels[change.after]}</td><td>{change.outcome}</td></tr>" for change in changes)
        else:
            sections.append("<p>This run grades existing answers. It cannot tell you whether a system instruction helped.</p><table><tr><th>Task</th><th>Check</th><th>Result</th><th>Evidence</th></tr>")

            sections.extend(f"<tr><td>{escape(str(answer.task_id))}</td><td>{escape(name)}</td><td>{verdict(decision)}</td><td>{escape(decision.evidence)}</td></tr>" for answer in self.answers for name, decision in answer.checks.items())

        sections.append(f"</table><p>Across individual checks, {stats.passed} passed, {stats.failed} failed and {stats.held} were held.</p>")

        if self.controls:
            sections.append(detail("Reference answers under the same tests", dumps({task_id: {name: verdict(decision) for name, decision in checks.items()} for task_id, checks in self.controls.items()}, indent=2)))

        sections.append("<h3>Inspect an answer</h3>")

        for answer in self.answers:
            task = questions[answer.task_id]

            sections.append(f"<details><summary>Task {escape(str(answer.task_id))} · {answer.variant} · Run {answer.repeat}</summary>")

            sections.append(detail("Original question", task.prompt) + detail("Answer", answer.output))

            sections.extend(detail(name + " · " + verdict(decision), decision.evidence) for name, decision in answer.checks.items())

            sections.append(detail("Original grading material", dumps(task.checks, ensure_ascii=False, indent=2) if not isinstance(task.checks, str) else task.checks))

            if task.expected_output is not None:
                sections.append(detail("Expected output or reference", str(task.expected_output)))

            sections.append(detail("Full record", answer.model_dump_json(indent=2)) + "</details>")

        for name, labels in self.labels.items():
            sections.append(detail("Independent review · " + name, calibrate(self.answers, name, labels).model_dump_json(indent=2)))

        sections.append(detail("Dataset and runtime", self.source.model_dump_json(indent=2) + "\n" + dumps(self.versions, indent=2)) + "</main>")

        return "".join(sections)
