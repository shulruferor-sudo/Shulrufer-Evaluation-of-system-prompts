from __future__ import annotations

from hashlib import sha256
from json    import dumps
from typing  import Optional

from datasets                import DatasetDict, load_dataset
from huggingface_hub.utils   import validate_repo_id
from pydantic                import JsonValue
from requests                import get

from .contracts import Source, Task, Text, checked
from .dataset   import value


class HuggingFace:
    dataset: DatasetDict
    metadata: dict[str, JsonValue]

    @checked
    def load_metadata(self, dataset_location: Text) -> dict[str, JsonValue]:
        validate_repo_id(dataset_location)

        response = get("https://datasets-server.huggingface.co/info", params={"dataset": dataset_location}, timeout=90)

        response.raise_for_status()

        self.metadata = response.json()

        return self.metadata

    @checked
    def load_dataset(self, dataset_location: Text, *, configuration: Optional[Text] = None) -> DatasetDict:
        self.load_metadata(dataset_location)

        self.dataset = load_dataset(dataset_location, name=configuration) if configuration else load_dataset(dataset_location)

        return self.dataset


@checked
def selected_task(*, dataset_location: Text, dataset: DatasetDict, split_name: Text, row_number: int, task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text]) -> tuple[Source, Task]:
    table = dataset[split_name]

    row = table[row_number]

    fields = dict(task_id=task_id_field, prompt=prompt_field, checks=checks_field, expected_output=expected_output_field)

    digest = sha256(dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

    source = Source(location=dataset_location, sha256=digest, file_format="huggingface", fields=fields, configuration=table.info.config_name, split=split_name, row_number=row_number)

    task = Task(task_id=value(row, task_id_field), prompt=value(row, prompt_field), checks=value(row, checks_field), expected_output=value(row, expected_output_field) if expected_output_field else None)

    return source, task
