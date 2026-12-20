from __future__ import annotations

from hashlib import sha256
from json    import dumps
from typing  import Annotated, Optional

from datasets              import DatasetDict, load_dataset
from huggingface_hub.utils import validate_repo_id
from pydantic              import Field, JsonValue
from requests              import get

from .contracts import Source, Task, Text, checked
from .dataset   import task_from_row


@checked
def dataset_metadata(dataset_location: Text) -> dict[str, JsonValue]:
    validate_repo_id(dataset_location)

    response = get("https://datasets-server.huggingface.co/info", params={"dataset": dataset_location}, timeout=90)

    response.raise_for_status()

    metadata = response.json()

    if not isinstance(metadata, dict) or not isinstance(metadata.get("dataset_info"), dict):
        raise ValueError("The dataset service did not return configuration metadata.")

    return metadata


@checked
def verified_splits(dataset: DatasetDict, metadata: dict[str, JsonValue], configuration: Optional[Text]) -> DatasetDict:
    if not dataset:
        raise ValueError("The dataset has no splits.")

    configurations = metadata["dataset_info"]

    selected = configuration or next(iter(dataset.values())).info.config_name

    if selected is None and len(configurations) == 1:
        selected = next(iter(configurations))

    if selected not in configurations or not isinstance(configurations[selected], dict):
        raise ValueError("The loaded configuration has no matching metadata.")

    published = configurations[selected]

    splits = published.get("splits")

    if splits and set(splits) != set(dataset):
        raise ValueError("Loaded split names differ from the published split names.")

    for name, table in dataset.items():
        if table.info.config_name is not None and table.info.config_name != selected:
            raise ValueError(f"Split {name!r} belongs to a different configuration.")

        size = splits[name].get("num_examples") if splits else None

        if size is not None and len(table) != size:
            raise ValueError(f"Split {name!r} has {len(table)} rows. The publisher reports {size}.")

        if published.get("features") and set(table.column_names) != set(published["features"]):
            raise ValueError(f"Split {name!r} has different columns from the published schema.")

    return dataset


class HuggingFace:
    dataset: DatasetDict
    metadata: dict[str, JsonValue]
    dataset_location: Text


    @checked
    def load_metadata(self: HuggingFace, dataset_location: Text) -> dict[str, JsonValue]:
        metadata = dataset_metadata(dataset_location)

        if hasattr(self, "dataset") and (self.dataset_location != dataset_location or self.metadata != metadata):
            del self.dataset

        self.dataset_location, self.metadata = dataset_location, metadata

        return metadata


    @checked
    def load_dataset(self: HuggingFace, dataset_location: Text, *, configuration: Optional[Text] = None) -> DatasetDict:
        metadata = dataset_metadata(dataset_location)

        if configuration is not None and configuration not in metadata["dataset_info"]:
            raise ValueError(f"No published metadata for configuration {configuration!r}.")

        dataset = load_dataset(dataset_location, name=configuration) if configuration else load_dataset(dataset_location)

        self.dataset_location, self.metadata, self.dataset = dataset_location, metadata, verified_splits(dataset, metadata, configuration)

        return self.dataset


@checked
def selected_task(*, dataset_location: Text, dataset: DatasetDict, split_name: Text, row_number: Annotated[int, Field(ge=0)], task_id_field: Text, prompt_field: Text, checks_field: Text, expected_output_field: Optional[Text]) -> tuple[Source, Task]:
    table = dataset[split_name]

    row = table[row_number]

    fields = dict(task_id=task_id_field, prompt=prompt_field, checks=checks_field, expected_output=expected_output_field)

    digest = sha256(dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    source = Source(location=dataset_location, sha256=digest, file_format="huggingface", fields=fields, configuration=table.info.config_name, split=split_name, row_number=row_number)

    return source, task_from_row(row, fields)
