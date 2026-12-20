from __future__ import annotations

from html import escape

from IPython.display import HTML, display
from ipywidgets      import Button, Dropdown, Layout, Output, Text, Textarea, VBox
from ipywidgets      import HTML as Label

from .contracts import checked
from .engine    import StandingInstructionEvaluation, Study
from .models    import configured_chat


@checked
def field(name: str, hint: str) -> Text:
    return Text(description=name, placeholder=hint, style={"description_width": "145px"}, layout=Layout(width="100%"))


@checked
def panel(evaluator: StandingInstructionEvaluation) -> VBox:
    title = Label("<h2>Evaluate a system instruction</h2>Use a direct file URL or a file path in this runtime. Enter the column names exactly as they appear in the dataset. Use dots for nested fields.")

    location = field("Dataset location", "HTTPS file URL or local path")

    kind = Dropdown(description="File format", options=[("JSON Lines", "jsonl"), ("JSON array", "json"), ("CSV table", "csv")], style={"description_width": "145px"})

    key = field("Task ID field", "Unique ID in each row")

    question = field("Question field", "Complete user prompt, including any required context")

    checks = field("Criteria field", "Original written criterion, list or named set of criteria")

    expected = field("Expected output", "Optional column name for the reference answer")

    load = Button(description="Load dataset", button_style="primary")

    preview = Label("Loading reads the dataset and counts the reviews. It makes no model calls.")

    instruction = Textarea(description="System instruction", placeholder="Enter the instruction you want to test.", style={"description_width": "145px"}, layout=Layout(width="100%", height="100px"))

    notice = Label("Compare sends the questions, instruction, answers and grading material to the configured models. Provider limits and charges may apply.")

    run = Button(description="Compare answers", button_style="success", disabled=True)

    output = Output()

    studies: list[Study] = []

    @checked
    def activate(change: dict) -> None:
        run.disabled = not (studies and instruction.value.strip())

    @checked
    def prepare(button: Button) -> None:
        run.disabled = True

        output.clear_output()

        study = evaluator.load(dataset_location=location.value, task_id_field=key.value, prompt_field=question.value, checks_field=checks.value, expected_output_field=expected.value or None, file_format=kind.value)

        count = study.review_count()

        studies[:] = [study]

        preview.value = f"<b>{len(study.tasks)} tasks loaded.</b> One comparison requests {len(study.tasks) * 2} answers and {count} reviews. First question<pre style='white-space:pre-wrap'>{escape(study.tasks[0].prompt[:500])}</pre>"

        activate({})

    @checked
    def invalidate(change: dict) -> None:
        run.disabled = True

        studies.clear()

        preview.value = "Load this selection to see the questions and request count."

    @checked
    def compare(button: Button) -> None:
        output.clear_output()

        with output:
            chat, performer, judge = configured_chat()

            result = studies[0].compare_rubrics(system_instruction=instruction.value, chat=chat, performer=performer, judge=judge)

            path = result.save()

            display(result, HTML(f"<p>Saved the report and data in <code>{escape(str(path))}</code>.</p>"))

    for widget in (location, kind, key, question, checks, expected):
        widget.observe(invalidate, names="value")

    instruction.observe(activate, names="value")

    load.on_click(prepare)

    run.on_click(compare)

    return VBox([title, location, kind, key, question, checks, expected, load, preview, instruction, notice, run, output], layout=Layout(width="100%", max_width="900px"))
