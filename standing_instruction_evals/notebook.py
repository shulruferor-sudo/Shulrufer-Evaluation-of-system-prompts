from __future__ import annotations

from html         import escape
from json         import dumps
from typing       import Optional
from urllib.parse import quote

from IPython.display import HTML, display
from ipywidgets      import BoundedIntText, Button, Dropdown, HBox, Layout, Output, Text, Textarea, VBox
from ipywidgets      import HTML as Label

from .contracts import Decisions, checked
from .ds1000    import prepare_selection
from .engine    import StandingInstructionEvaluation, Study
from .hub       import selected_task
from .judges    import Grader
from .models    import configured_chat


@checked
def field(name: str, hint: str) -> Text:
    return Text(description=name, placeholder=hint, style={"description_width": "145px"}, layout=Layout(width="100%"))


@checked
def panel(evaluator: StandingInstructionEvaluation) -> VBox:
    title = Label("<h2>Evaluate a system instruction</h2>Enter a Hugging Face dataset name or choose a file format. Loading makes no model calls.")

    location = field("Dataset location", "owner/dataset")

    kind = Dropdown(description="Source", options=[("Hugging Face", "huggingface"), ("JSON Lines", "jsonl"), ("JSON array", "json"), ("CSV table", "csv")])

    configuration = field("Configuration", "Optional subset name")

    metadata = Button(description="View metadata")

    load = Button(description="Load dataset", button_style="primary")

    details = Label()

    counts = Label()

    split = Dropdown(description="View split")

    row = BoundedIntText(description="Row index", min=0)

    record = Label()

    selection = VBox([HBox([split, row]), record], layout=Layout(display="none"))

    key = field("Task ID field", "Unique ID in each row")

    question = field("Question field", "Complete user prompt")

    checks = field("Criteria field", "Original criterion, list or named set of criteria")

    expected = field("Expected output", "Optional reference answer field")

    prepare = Button(description="Use this row", button_style="primary")

    mapping = VBox([key, question, checks, expected, prepare], layout=Layout(display="none"))

    preview = Label()

    instruction = Textarea(description="System instruction", placeholder="Enter the instruction you want to test.", style={"description_width": "145px"}, layout=Layout(width="100%", height="100px"))

    notice = Label()

    run = Button(description="Compare answers", button_style="success", disabled=True)

    output = Output()

    study: Optional[Study] = None

    grader: Optional[Grader] = None

    controls: dict[str, Decisions] = {}


    @checked
    def activate(change: dict[str, object]) -> None:
        run.disabled = not (study and instruction.value.strip())


    @checked
    def clear(change: dict[str, object]) -> None:
        nonlocal study, grader, controls

        study, grader, controls = None, None, {}

        preview.value = ""

        run.disabled = True

        output.outputs = ()


    @checked
    def reset(change: dict[str, object]) -> None:
        clear(change)

        hub = kind.value == "huggingface"

        notice.value = "Compare sends the selected material to the configured models. Provider limits and charges may apply."

        location.placeholder = "owner/dataset" if hub else "HTTPS file URL or local path"

        metadata.layout.display = configuration.layout.display = "" if hub else "none"

        mapping.layout.display = "none" if hub else ""

        selection.layout.display = prepare.layout.display = "none"

        details.value = counts.value = record.value = ""

        for widget in (key, question, checks, expected):
            widget.value = ""


    @checked
    def describe(expanded: bool) -> None:
        address = "https://huggingface.co/api/datasets/" + quote(location.value) + "/croissant"

        data = escape(dumps(evaluator.metadata, ensure_ascii=False, indent=2))

        state = " open" if expanded else ""

        details.value = f"<details{state}><summary>Dataset metadata</summary><pre style='max-height:300px;overflow:auto'>{data}</pre></details><a href='{address}' target='_blank' rel='noopener'>Croissant metadata</a>"


    @checked
    def inspect(button: Button) -> None:
        with output:
            evaluator.load_metadata(location.value)

            if not hasattr(evaluator, "dataset"):
                reset({})

            describe(expanded=True)


    @checked
    def show_row(change: dict[str, object]) -> None:
        clear(change)

        if row.disabled:
            record.value = "This split contains no rows."

            return

        item = evaluator.dataset[split.value][row.value]

        content = "".join(f"<details><summary>{escape(name)}</summary><pre style='white-space:pre-wrap'>{escape(value if isinstance(value, str) else dumps(value, ensure_ascii=False, indent=2, default=str))}</pre></details>" for name, value in item.items())

        record.value = content.replace("<details>", "<details open>", 1)


    @checked
    def show_split(change: dict[str, object]) -> None:
        clear(change)

        size = len(evaluator.dataset[split.value])

        row.disabled = prepare.disabled = size == 0

        row.max = max(0, size - 1)

        row.value = 0

        show_row({})


    @checked
    def prepare_row(button: Button) -> None:
        nonlocal study, grader, controls

        clear({})

        with output:
            source, task = selected_task(dataset_location=location.value, dataset=evaluator.dataset, split_name=split.value, row_number=row.value, task_id_field=key.value, prompt_field=question.value, checks_field=checks.value, expected_output_field=expected.value or None)

            selected = Study(source=source, tasks=(task,))

            if location.value == "xlangai/DS-1000":
                selected, grader, controls = prepare_selection(selected)

                control = controls[str(task.task_id)]["DS-1000"]

                preview.value = f"<b>Problem {escape(str(task.task_id))}</b> · Reference solution · {escape(control.evidence)}"

                if control.passed:
                    study = selected
            else:
                preview.value = f"One task selected. Comparing asks for 2 answers and {selected.review_count()} reviews."

                study = selected

        activate({})


    @checked
    def load_source(button: Button) -> None:
        nonlocal study

        clear({})

        with output:
            if kind.value == "huggingface":
                selection.layout.display = mapping.layout.display = "none"

                details.value = counts.value = record.value = ""

                dataset = evaluator.load_dataset(location.value, configuration=configuration.value or None)

                describe(expanded=False)

                sizes = " · ".join(f"{escape(name)} ({len(table):,} rows)" for name, table in dataset.items())

                counts.value = f"<p><b>{escape(location.value)}</b> · {sizes}</p>"

                split.unobserve(show_split, names="value")

                split.options = list(dataset)

                split.index = 0

                split.observe(show_split, names="value")

                show_split({})

                if location.value == "xlangai/DS-1000":
                    key.value, question.value, checks.value, expected.value = "metadata.problem_id", "prompt", "code_context", "reference_code"

                    prepare.description = "Test reference"

                    notice.value = "Test reference runs the original tests in a restricted process. Compare requests two answers from the configured model. Provider charges may apply."
                else:
                    prepare.description = "Use this row"

                selection.layout.display = mapping.layout.display = prepare.layout.display = ""
            else:
                selected = evaluator.load(dataset_location=location.value, task_id_field=key.value, prompt_field=question.value, checks_field=checks.value, expected_output_field=expected.value or None, file_format=kind.value)

                preview.value = f"<b>{len(selected.tasks)} tasks loaded.</b> One comparison requests {len(selected.tasks) * 2} answers and {selected.review_count()} reviews. First question<pre style='white-space:pre-wrap'>{escape(selected.tasks[0].prompt[:500])}</pre>"

                study = selected

        activate({})


    @checked
    def compare(button: Button) -> None:
        output.clear_output()

        with output:
            chat, performer, judge = configured_chat()

            if grader:
                result = study.compare(system_instruction=instruction.value, chat=chat, performer=performer, grader=grader)

                result.controls.update(controls)
            else:
                result = study.compare_rubrics(system_instruction=instruction.value, chat=chat, performer=performer, judge=judge)

            path = result.save()

            display(result, HTML(f"<p>Saved the report and data in <code>{escape(str(path))}</code>.</p>"))

    for widget in (location, kind, configuration):
        widget.observe(reset, names="value")

    for widget in (key, question, checks, expected):
        widget.observe(clear, names="value")

    split.observe(show_split, names="value")

    row.observe(show_row, names="value")

    instruction.observe(activate, names="value")

    metadata.on_click(inspect)

    load.on_click(load_source)

    prepare.on_click(prepare_row)

    run.on_click(compare)

    reset({})

    return VBox([title, location, kind, configuration, HBox([load, metadata]), VBox([counts, details]), selection, mapping, preview, instruction, notice, run, output], layout=Layout(width="100%", max_width="900px"))
