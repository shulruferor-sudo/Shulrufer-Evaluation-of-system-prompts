from __future__ import annotations

from collections        import Counter
from datetime           import UTC, datetime
from hashlib            import sha256
from html               import escape
from importlib.metadata import distributions
from json               import dumps
from pathlib            import Path
from platform           import python_version
from typing             import Optional
from uuid               import uuid4

from pydantic import Field, StrictBool

from .contracts import Answer, Calibration, Change, Decision, Record, Source, Summary, Task, Text, checked
from .metrics   import calibrate, total_cost, transition


@checked
def runtime() -> dict[str, str]:
    packages = {"datasets", "scipy", "pandas", "numpy", "pyseccomp", "pydantic", "requests", "standing-instruction-evals"}

    return {"python": python_version(), **{p.name: p.version for p in distributions() if p.name in packages}}


@checked
def verdict(decision: Optional[Decision]) -> str:
    return {True: "Pass", False: "Fail", None: "Held"}[decision.passed] if decision else "Held"


@checked
def detail(label: str, text: str) -> str:
    return f"<details><summary>{escape(label)}</summary><pre>{escape(text)}</pre></details>"


@checked
def compare_check(left: Answer, right: Answer, name: Text) -> Change:
    before, after = left.checks.get(name), right.checks.get(name)

    first = before.passed if before else None

    second = after.passed if after else None

    judge_a = before.review.reply.model if before and before.review else None

    judge_b = after.review.reply.model if after and after.review else None

    matched = left.request.reply.model == right.request.reply.model and judge_a == judge_b

    return Change(task_id=left.task_id, repeat=left.repeat, check=name, before=first, after=second, outcome=transition(first, second) if matched else "Held")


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
    def pairs(self, check: Optional[Text] = None) -> list[Change]:
        indexed = {(a.task_id, a.repeat, a.variant): a for a in self.answers}

        pairs = [(a, indexed[a.task_id, a.repeat, "Instruction"]) for a in self.answers if a.variant == "Baseline"]

        return [compare_check(left, right, name) for left, right in pairs for name in dict.fromkeys([*left.checks, *right.checks]) if check is None or check == name]

    @checked
    def label(self, check: Text, labels: dict[Text, StrictBool]) -> Calibration:
        counts = calibrate(self.answers, check, labels)

        self.labels[check] = dict(labels)

        return counts

    @checked
    def summary(self) -> Summary:
        results = Counter(verdict(item) for answer in self.answers for item in answer.checks.values())

        calls = [call for answer in self.answers for call in [answer.request, *(item.review for item in answer.checks.values())] if call]

        tokens = [call.reply.tokens for call in calls]

        changes = Counter(pair.outcome for pair in self.pairs())

        return Summary(tasks=len(self.tasks), answers=len(self.answers), passed=results["Pass"], failed=results["Fail"], held=results["Held"], model_calls=len(calls), tokens=sum(tokens) if tokens and None not in tokens else None, cost=total_cost([call.reply.cost for call in calls]), changes=dict(changes))

    @checked
    def save(self, directory: str = "reports") -> Path:
        path = Path(directory) / self.run_id

        path.mkdir(parents=True, exist_ok=True)

        calibration = {name: calibrate(self.answers, name, labels).model_dump() for name, labels in self.labels.items()}

        digest = sha256(self.system_instruction.encode()).hexdigest() if self.system_instruction else None

        data = dict(**self.model_dump(mode="json"), summary=self.summary().model_dump(), pairs=[change.model_dump() for change in self.pairs()], calibration=calibration, instruction_sha256=digest)

        (path / "run.json").write_text(dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

        (path / "report.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Evaluation results</title><body>' + self._repr_html_() + "</body></html>", encoding="utf-8")

        return path

    @checked
    def _repr_html_(self) -> str:
        stats = self.summary()

        questions = {task.task_id: task for task in self.tasks}

        title = "What changed with the instruction?" if self.system_instruction else "How did the recorded answers perform?"

        style = """<style>.evaluation{font:16px/1.55 system-ui,sans-serif;color:#153442;background:white;padding:18px;max-width:980px;margin:auto;overflow:auto}.evaluation h2,.evaluation h3{color:#153442}.evaluation h2{margin:0}.evaluation table{border-collapse:collapse;width:100%}.evaluation th,.evaluation td{text-align:left;border-bottom:1px solid #ccd9df;padding:9px;font-size:15px;overflow-wrap:anywhere}.evaluation th{background:#e8f2ef}.evaluation summary{cursor:pointer;font-weight:600}.evaluation details{padding:9px;border-bottom:1px solid #d7e1e4}.evaluation pre{color:#163240;background:#f1f6f8;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px}.evaluation p{font-size:16px}</style>"""

        out = [style, f'<main class="evaluation"><h2>{title}</h2><p>{stats.tasks} tasks · {stats.answers} answers · {stats.model_calls} model calls</p>']

        if self.system_instruction:
            out.append(detail("System instruction", self.system_instruction))

            out.append("<p>Each row compares the same check on the same task. Held means the comparison could not be established.</p><table><tr><th>Task</th><th>Run</th><th>Check</th><th>Without</th><th>With</th><th>Change</th></tr>")

            labels = {True: "Pass", False: "Fail", None: "Held"}

            out.extend(f"<tr><td>{escape(str(c.task_id))}</td><td>{c.repeat}</td><td>{escape(c.check)}</td><td>{labels[c.before]}</td><td>{labels[c.after]}</td><td>{c.outcome}</td></tr>" for c in self.pairs())
        else:
            out.append("<p>This run grades existing answers. It cannot tell you whether a system instruction helped.</p><table><tr><th>Task</th><th>Check</th><th>Result</th><th>Evidence</th></tr>")

            out.extend(f"<tr><td>{escape(str(a.task_id))}</td><td>{escape(name)}</td><td>{verdict(d)}</td><td>{escape(d.evidence)}</td></tr>" for a in self.answers for name, d in a.checks.items())

        out.append(f"</table><p>Across individual checks, {stats.passed} passed, {stats.failed} failed and {stats.held} were held.</p>")

        if self.controls:
            out.append(detail("Reference answers under the same tests", dumps({k: {n: verdict(d) for n, d in v.items()} for k, v in self.controls.items()}, indent=2)))

        out.append("<h3>Inspect an answer</h3>")

        for answer in self.answers:
            task = questions[answer.task_id]

            out.append(f"<details><summary>Task {escape(str(answer.task_id))} · {answer.variant} · Run {answer.repeat}</summary>")

            out.append(detail("Original question", task.prompt) + detail("Answer", answer.output))

            out.extend(detail(name + " · " + verdict(d), d.evidence) for name, d in answer.checks.items())

            out.append(detail("Original grading material", dumps(task.checks, ensure_ascii=False, indent=2) if not isinstance(task.checks, str) else task.checks))

            if task.expected_output is not None:
                out.append(detail("Expected output or reference", str(task.expected_output)))

            out.append(detail("Full record", answer.model_dump_json(indent=2)) + "</details>")

        for name, labels in self.labels.items():
            out.append(detail("Independent review · " + name, calibrate(self.answers, name, labels).model_dump_json(indent=2)))

        out.append(detail("Dataset and runtime", self.source.model_dump_json(indent=2) + "\n" + dumps(self.versions, indent=2)) + "</main>")

        return "".join(out)
