from __future__ import annotations

import argparse

from pathlib import Path

from .contracts import checked
from .engine    import StandingInstructionEvaluation
from .models    import configured_chat


@checked
def main() -> int:
    parser = argparse.ArgumentParser(description="Compare answers with and without one instruction using written criteria from a dataset.")

    parser.add_argument("dataset_location")

    parser.add_argument("--task-id-field", required=True)

    parser.add_argument("--prompt-field", required=True)

    parser.add_argument("--checks-field", required=True)

    parser.add_argument("--expected-output-field")

    parser.add_argument("--file-format", choices=["jsonl", "json", "csv"], default="jsonl")

    parser.add_argument("--instruction-file", type=Path, required=True)

    parser.add_argument("--repeats", type=int, default=1)

    parser.add_argument("--output", default="reports")

    args = parser.parse_args()

    study = StandingInstructionEvaluation.load(dataset_location=args.dataset_location, task_id_field=args.task_id_field, prompt_field=args.prompt_field, checks_field=args.checks_field, expected_output_field=args.expected_output_field, file_format=args.file_format)

    chat, performer, judge = configured_chat()

    report = study.compare_rubrics(system_instruction=args.instruction_file.read_bytes().decode("utf-8"), chat=chat, performer=performer, judge=judge, repeats=args.repeats)

    report.save(args.output)

    summary = report.summary()

    return 2 if summary.held or summary.changes.get("Held") else 0
