from __future__ import annotations

from csv            import reader
from functools      import reduce
from hashlib        import sha256
from io             import StringIO
from json           import loads
from operator       import getitem
from pathlib        import Path
from typing         import Optional
from urllib.parse   import urlsplit
from urllib.request import urlopen

from pydantic import JsonValue, TypeAdapter

from .contracts import Format, Identifier, Source, Task, Text, checked


Row = dict[str, JsonValue]

identifier = TypeAdapter(Identifier)


def distinct_keys(pairs: list[tuple[str, JsonValue]]) -> Row:
    record = dict(pairs)

    if len(record) != len(pairs):
        raise ValueError("Each field name must occur only once in a record.")

    return record


@checked
def read_rows(dataset_location: Text, file_format: Format) -> tuple[list[Row], str]:
    if urlsplit(dataset_location).scheme in {"https", "file"}:
        with urlopen(dataset_location, timeout=90) as response:
            content = response.read()
    else:
        content = Path(dataset_location).read_bytes()

    text = content.decode("utf-8-sig")

    if file_format == "jsonl":
        rows = [loads(line, object_pairs_hook=distinct_keys) for line in text.split("\n") if line.strip()]
    elif file_format == "json":
        rows = loads(text, object_pairs_hook=distinct_keys)
    else:
        records = reader(StringIO(text, newline=""), strict=True)

        columns = next(records, [])

        if not columns or len(columns) != len(set(columns)) or not all(column.strip() for column in columns):
            raise ValueError("CSV columns require distinct, nonempty names.")

        rows = [dict(zip(columns, record, strict=True)) for record in records if record]

    return rows, sha256(content).hexdigest()


def value(row: Row, field: Text) -> JsonValue:
    return row[field] if field in row else reduce(getitem, field.split("."), row)


def index_rows(rows: list[Row], task_id_field: Text) -> dict[Identifier, Row]:
    indexed = {}

    for row in rows:
        task_id = identifier.validate_python(value(row, task_id_field), strict=True)

        if task_id in indexed:
            raise ValueError(f"Duplicate task ID {task_id!r}.")

        indexed[task_id] = row

    return indexed


def task_from_row(row: Row, fields: dict[str, Optional[Text]]) -> Task:
    return Task(**{name: value(row, field) if field is not None else None for name, field in fields.items()})


@checked
def read_tasks(dataset_location: Text, task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text], file_format: Format, task_ids: Optional[tuple[Identifier, ...]]) -> tuple[Source, list[Task]]:
    rows, digest = read_rows(dataset_location, file_format)

    fields = dict(task_id=task_id_field, prompt=prompt_field, checks=checks_field, expected_output=expected_output_field)

    source = Source(location=dataset_location, sha256=digest, fields=fields, file_format=file_format)

    indexed = index_rows(rows, task_id_field)

    selected = tuple(indexed) if task_ids is None else task_ids

    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select at least one task and use each task ID only once.")

    return source, [task_from_row(indexed[task_id], fields) for task_id in selected]
