from json          import dumps, loads
from pathlib       import Path
from tempfile      import TemporaryDirectory
from typing        import Self
from unittest      import TestCase
from unittest.mock import Mock, patch

from datasets import Dataset, DatasetDict
from pydantic import ValidationError

from standing_instruction_evals           import Message, Reply, StandingInstructionEvaluation, Study
from standing_instruction_evals.contracts import Source, Task
from standing_instruction_evals.dataset   import index_rows, read_rows
from standing_instruction_evals.ds1000    import prepare_study
from standing_instruction_evals.hub       import selected_task
from standing_instruction_evals.metrics   import transition


def scripted_chat(model: str, messages: tuple[Message, ...]) -> Reply:
    if model == "writer":
        return Reply(model="writer-version", text="with" if len(messages) == 2 else "without", tokens=3, cost=0.01)

    answer = loads(messages[-1].content)["answer"]

    return Reply(model=model, text="PASS | Evidence" if answer == "with" else "FAIL | Evidence", tokens=2, cost=0.02)


def rubric_study() -> Study:
    source = Source(location="fixture", sha256="0" * 64, file_format="jsonl", fields={})

    task = Task(task_id=7, prompt="<question>\n", checks={"A": "First", "B": "Second"}, expected_output="Reference")

    return Study(source=source, tasks=(task,))


class DatasetIntegrity(TestCase):
    def test_metadata_precedes_loading_and_a_failed_refresh_preserves_both_objects(self: Self) -> None:
        evaluator = StandingInstructionEvaluation()

        dataset = DatasetDict({"train": Dataset.from_dict({"text": ["a"]}), "test": Dataset.from_dict({"text": ["b", "c"]})})

        published = {"dataset_info": {"sample": {"features": {"text": {}}, "splits": {"train": {"num_examples": 1}, "test": {"num_examples": 2}}}}}

        calls = Mock()

        with patch("standing_instruction_evals.hub.get", calls.metadata), patch("standing_instruction_evals.hub.load_dataset", calls.load):
            calls.metadata.return_value.json.return_value = published

            calls.load.return_value = dataset

            self.assertIs(evaluator.load_dataset("owner/first", configuration="sample"), dataset)

            self.assertEqual([call[0] for call in calls.mock_calls], ["metadata", "metadata().raise_for_status", "metadata().json", "load"])

            calls.load.assert_called_once_with("owner/first", name="sample")

            metadata = evaluator.metadata

            calls.metadata.return_value.json.return_value = {"dataset_info": {"sample": {"splits": {"train": {"num_examples": 2}}}}}

            with self.assertRaises(ValueError):
                evaluator.load_dataset("owner/second")

            calls.load.side_effect = TimeoutError

            with self.assertRaises(TimeoutError):
                evaluator.load_dataset("owner/second")

            self.assertIs(evaluator.dataset, dataset)

            self.assertIs(evaluator.metadata, metadata)

            self.assertEqual(evaluator.dataset_location, "owner/first")

            calls.load.side_effect = None

            calls.metadata.return_value.json.return_value = published

            self.assertIs(evaluator.load_dataset("owner/second"), dataset)

            calls.load.assert_called_with("owner/second")


    def test_invalid_configuration_stops_before_data_download(self: Self) -> None:
        evaluator = StandingInstructionEvaluation()

        with patch("standing_instruction_evals.hub.get") as response, patch("standing_instruction_evals.hub.load_dataset") as loader:
            response.return_value.json.return_value = {"dataset_info": {"first": {}, "second": {}}}

            with self.assertRaises(ValueError):
                evaluator.load_dataset("owner/data", configuration="missing")

            loader.assert_not_called()


    def test_mismatched_count_or_columns_cannot_replace_a_valid_dataset(self: Self) -> None:
        evaluator = StandingInstructionEvaluation()

        dataset = DatasetDict({"test": Dataset.from_dict({"prompt": ["one"]})})

        with patch("standing_instruction_evals.hub.get") as response, patch("standing_instruction_evals.hub.load_dataset", return_value=dataset):
            response.return_value.json.return_value = {"dataset_info": {"default": {"features": {"prompt": {}}, "splits": {"test": {"num_examples": 1}}}}}

            evaluator.load_dataset("owner/data")

            for description in ({"features": {"other": {}}}, {"splits": {"test": {"num_examples": 2}}}):
                response.return_value.json.return_value = {"dataset_info": {"default": description}}

                with self.assertRaises(ValueError):
                    evaluator.load_dataset("owner/changed")

                self.assertEqual(evaluator.dataset_location, "owner/data")


    def test_literal_paths_unicode_and_ordered_ids(self: Self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks #1.jsonl"

            rows = [{"id": 1, "question": "a\u2028b\n", "rules": ["A"]}, {"id": "01", "question": "שאלה", "rules": ["B"]}]

            path.write_text("\n".join(dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8-sig")

            study = StandingInstructionEvaluation.load(dataset_location=str(path), task_id_field="id", prompt_field="question", checks_field="rules", expected_output_field=None, task_ids=("01", 1))

            self.assertEqual([(task.task_id, task.prompt) for task in study.tasks], [("01", "שאלה"), (1, "a\u2028b\n")])


    def test_ambiguous_records_are_rejected(self: Self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks"

            for file_format, content in (("jsonl", '{"id":1,"id":2}'), ("csv", "id,id\n1,2"), ("csv", "id,question\n1"), ("csv", "id,question\n1,2,3")):
                path.write_text(content, encoding="utf-8")

                with self.assertRaises(ValueError):
                    read_rows(str(path), file_format)

        with self.assertRaises(ValueError):
            index_rows([{"id": 1}, {"id": 1}], "id")

        with self.assertRaises(ValidationError):
            index_rows([{"id": True}], "id")


    def test_same_row_mapping_for_hub_and_file(self: Self) -> None:
        row = {"meta": {"id": 42}, "prompt": "Source\n", "checks": {"first": "Complete"}, "expected": [1, 2]}

        mapping = dict(task_id_field="meta.id", prompt_field="prompt", checks_field="checks", expected_output_field="expected")

        dataset = DatasetDict({"validation": Dataset.from_list([row])})

        source, task = selected_task(dataset_location="owner/data", dataset=dataset, split_name="validation", row_number=0, **mapping)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.json"

            path.write_text(dumps([row]), encoding="utf-8")

            study = StandingInstructionEvaluation.load(dataset_location=str(path), file_format="json", **mapping)

        self.assertEqual(study.tasks, (task,))

        self.assertEqual(study.source.fields, source.fields)

        self.assertEqual((source.split, source.row_number), ("validation", 0))


class EvaluationIntegrity(TestCase):
    def test_invalid_studies_and_shared_model_fail_before_dispatch(self: Self) -> None:
        study = rubric_study()

        for tasks in ((), study.tasks * 2):
            with self.assertRaises(ValueError):
                Study(source=study.source, tasks=tasks)

        chat = Mock()

        with self.assertRaises(ValueError):
            study.compare_rubrics(system_instruction="Instruction", chat=chat, performer="writer", judge="writer")

        chat.assert_not_called()


    def test_all_verdict_transitions(self: Self) -> None:
        verdicts = (True, False, None)

        self.assertEqual([[transition(before, after) for after in verdicts] for before in verdicts], [["Stable pass", "Regressed", "Held"], ["Improved", "Stable fail", "Held"], ["Held", "Held", "Held"]])


    def test_incomplete_or_duplicated_pairs_never_count_as_gains(self: Self) -> None:
        report = rubric_study().compare_rubrics(system_instruction="Instruction", chat=scripted_chat, performer="writer", judge="judge")

        self.assertEqual(report.summary().changes, {"Improved": 2})

        for answer in report.answers:
            partial = report.model_copy(update={"answers": [answer]})

            self.assertEqual(partial.summary().changes, {"Held": 2})

        duplicate = report.model_copy(update={"answers": report.answers * 2})

        with self.assertRaises(ValueError):
            duplicate.pairs()


    def test_requested_and_served_model_changes_are_held(self: Self) -> None:
        report = rubric_study().compare_rubrics(system_instruction="Instruction", chat=scripted_chat, performer="writer", judge="judge")

        baseline, instruction = report.answers

        changed = instruction.request.model_copy(update={"model": "other-writer"})

        different = instruction.model_copy(update={"request": changed})

        self.assertEqual(report.model_copy(update={"answers": [baseline, different]}).summary().changes, {"Held": 2})

        different = instruction.model_copy(update={"request": None})

        self.assertEqual(report.model_copy(update={"answers": [baseline, different]}).summary().changes, {"Held": 2})


    def test_unsupported_reviews_are_held_and_excluded_from_disagreements(self: Self) -> None:
        for identity, verdict in (("writer", "PASS | reason"), ("writer-version", "PASS | reason"), ("judge", "PASS\n| reason"), ("judge", "FAIL | one\rtwo"), ("judge", "HELD | missing")):
            responses = [Reply(model="writer-version", text="answer"), Reply(model=identity, text=verdict), Reply(model=identity, text=verdict)]

            report = rubric_study().compare_rubrics(system_instruction="Instruction", chat=Mock(side_effect=responses * 2), performer="writer", judge="judge")

            self.assertEqual(report.summary().changes, {"Held": 2})

            calibration = report.label("A", {report.answers[0].session_id: True})

            self.assertEqual((calibration.held, calibration.disagreements, calibration.specificity), (2, [], None))


    def test_paired_costs_output_and_saved_evidence(self: Self) -> None:
        report = rubric_study().compare_rubrics(system_instruction="Instruction", chat=scripted_chat, performer="writer", judge="judge", repeats=2)

        summary = report.summary()

        self.assertEqual((summary.model_calls, summary.tokens, summary.cost), (12, 28, "0.20"))

        self.assertEqual(report.to_html(), report._repr_html_())

        self.assertNotIn("<question>", report.to_html())

        labels = dict(zip((answer.session_id for answer in report.answers), (False, True, False, True), strict=True))

        calibration = report.label("A", labels)

        self.assertEqual((calibration.failure_recall, calibration.specificity, calibration.flag_precision), (0.5, 0.5, 0.5))

        with TemporaryDirectory() as directory:
            path = report.save(directory)

            evidence = loads((path / "run.json").read_text(encoding="utf-8"))

            self.assertEqual(evidence["pairs"], [change.model_dump() for change in report.pairs()])

            self.assertEqual(evidence["calibration"]["A"], calibration.model_dump())

            self.assertIn(report.to_html(), (path / "report.html").read_text(encoding="utf-8"))


    def test_usage_and_model_reply_types_are_enforced(self: Self) -> None:
        for usage in ({"tokens": -1}, {"cost": -0.1}, {"cost": float("nan")}, {"tokens": True}):
            with self.assertRaises(ValidationError):
                Reply(model="writer", text="answer", **usage)

        with self.assertRaises(ValidationError):
            rubric_study().compare_rubrics(system_instruction="Instruction", chat=Mock(return_value=42), performer="writer", judge="judge")


    def test_reference_is_bound_to_the_original_task(self: Self) -> None:
        source = rubric_study().source

        task = Task(task_id=7, prompt="Question", checks="Original tests", expected_output="Reference")

        with patch("standing_instruction_evals.ds1000.native", return_value=(True, "Reference passed")) as native:
            study, grade, references = prepare_study(Study(source=source, tasks=(task,)))

            changed = task.model_copy(update={"checks": "Different tests"})

            self.assertIsNone(grade(changed, "answer")["DS-1000"].passed)

            native.assert_called_once_with(task.checks, task.expected_output)


    def test_failed_reference_suppresses_candidate_execution(self: Self) -> None:
        task = Task(task_id=7, prompt="Question", checks="Original tests", expected_output="Reference")

        with patch("standing_instruction_evals.ds1000.native", return_value=(None, "Unavailable")) as native:
            study, grade, references = prepare_study(Study(source=rubric_study().source, tasks=(task,)))

            self.assertIsNone(grade(task, "answer")["DS-1000"].passed)

            native.assert_called_once_with(task.checks, task.expected_output)
