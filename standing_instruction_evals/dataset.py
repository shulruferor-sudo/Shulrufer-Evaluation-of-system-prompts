from __future__ import annotations

from csv            import DictReader
from functools      import reduce
from hashlib        import sha256
from io             import StringIO
from json           import loads
from operator       import getitem
from pathlib        import Path
from typing         import Annotated, Optional
from urllib.parse   import urljoin
from urllib.request import urlopen

from pydantic import Field, JsonValue, TypeAdapter

from .contracts import Format, Identifier, Source, Task, Text, checked


@checked
def distinct_keys(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    keys = [key for key, value in pairs]

    return dict(zip(dict.fromkeys(keys), (value for key, value in pairs), strict=True))


@checked
def read_rows(dataset_location: Text, file_format: Format) -> tuple[list[dict[str, JsonValue]], str]:
    location = urljoin(Path.cwd().as_uri() + "/", dataset_location)

    with urlopen(location, timeout=90) as response:
        content = response.read()

    text = content.decode("utf-8-sig")

    if file_format == "jsonl":
        rows = [loads(line, object_pairs_hook=distinct_keys) for line in text.splitlines() if line.strip()]
    elif file_format == "json":
        rows = loads(text, object_pairs_hook=distinct_keys)
    else:
        reader = DictReader(StringIO(text, newline=""))
        distinct_keys([(name, None) for name in reader.fieldnames])
        rows = list(reader)

    return rows, sha256(content).hexdigest()


@checked
def value(row: dict[str, JsonValue], field: Text) -> JsonValue:
    return row[field] if field in row else reduce(getitem, field.split("."), row)


@checked
def index_rows(rows: list[dict[str, JsonValue]], task_id_field: Text) -> dict[Identifier, dict[str, JsonValue]]:
    return dict(zip(dict.fromkeys(value(row, task_id_field) for row in rows), rows, strict=True))


@checked
def read_tasks(dataset_location: Text, task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text], file_format: Format, task_ids: Optional[tuple[Identifier, ...]]) -> tuple[Source, list[Task]]:
    rows, digest = read_rows(dataset_location, file_format)

    fields = dict(task_id=task_id_field, prompt=prompt_field, checks=checks_field, expected_output=expected_output_field)

    source = Source(location=dataset_location, sha256=digest, fields=fields, file_format=file_format)

    index = index_rows(rows, task_id_field)

    selected = list(index) if task_ids is None else list(task_ids)

    TypeAdapter(Annotated[set[Identifier], Field(min_length=max(1, len(selected)))]).validate_python(set(selected), strict=True)

    tasks = [Task(task_id=key, prompt=value(index[key], prompt_field), checks=value(index[key], checks_field), expected_output=value(index[key], expected_output_field) if expected_output_field else None) for key in selected]

    return source, tasks
