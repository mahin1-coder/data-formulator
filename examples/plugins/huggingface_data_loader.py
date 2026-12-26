# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Browse and import public, tabular Hugging Face splits through the Dataset Viewer."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote

import pyarrow as pa
import requests
from data_formulator.data_loader.external_data_loader import (
    MAX_IMPORT_ROWS,
    ExternalDataLoader,
    SourceTableMissing,
    apply_import_projection,
)
from data_formulator.data_loader.query_runtime import check_cancelled

_VIEWER = "https://datasets-server.huggingface.co"
_PAGE_ROWS = 100
_MAX_ROWS = min(MAX_IMPORT_ROWS, 1_000)
_MAX_PAGE_BYTES = 4 * 1024 * 1024
_ID_PART = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"


def _get(endpoint: str, **params: Any) -> dict:
    """Read a bounded public response. Dataset names are always query parameters."""
    check_cancelled()
    with requests.Session() as session:
        session.trust_env = False  # This public connector needs no ambient credentials.
        with session.get(
            f"{_VIEWER}/{endpoint}", params=params, timeout=15, stream=True, allow_redirects=False
        ) as response:
            if response.status_code != 200:
                hint = {
                    401: "Choose a public, ungated dataset.",
                    403: "Choose a public, ungated dataset.",
                    404: "Check the dataset ID and its availability in the Dataset Viewer.",
                    429: "Wait before retrying this request.",
                }.get(response.status_code, "Check Dataset Viewer availability and try again.")
                raise ValueError(f"Hugging Face Viewer returned HTTP {response.status_code}. {hint}")
            body = bytearray()
            for chunk in response.iter_content(65536):
                check_cancelled()
                if len(body) + len(chunk) > _MAX_PAGE_BYTES:
                    raise ValueError("Viewer response exceeds 4 MiB. Select a smaller sample.")
                body.extend(chunk)
    try:
        result = json.loads(body)
    except ValueError as exc:
        raise ValueError("The Dataset Viewer returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise ValueError("Unexpected Dataset Viewer response.")
    return result


class HuggingFaceDataLoader(ExternalDataLoader):
    DISPLAY_NAME = "Hugging Face Datasets"
    DESCRIPTION = "Browse public dataset splits and import up to 1,000 tabular rows from the Dataset Viewer."

    @staticmethod
    def list_params() -> list[dict[str, Any]]:
        return [
            {
                "name": "dataset",
                "type": "string",
                "required": True,
                "tier": "connection",
                "description": "Public Hub dataset ID, e.g. scikit-learn/iris",
            }
        ]

    @staticmethod
    def auth_instructions() -> str:
        return (
            "Enter a public dataset ID such as `scikit-learn/iris`. Select a configuration/split "
            "from the catalog. Only datasets available through the public Viewer are supported."
        )

    @classmethod
    def query_capabilities(cls) -> dict[str, Any]:
        return {
            **super().query_capabilities(),
            "guidance": "Select columns and up to 1,000 rows in source order. Filter and sort after import.",
        }

    def __init__(self, params: dict[str, Any]):
        dataset = str(params.get("dataset") or "").strip()
        if not re.fullmatch(rf"(?:{_ID_PART}/)?{_ID_PART}", dataset):
            raise ValueError("Enter a Hugging Face dataset ID such as scikit-learn/iris.")
        self.params = {"dataset": dataset}
        self._splits: dict[str, tuple[str, str]] = {}

    def list_tables(self, table_filter: str | None = None) -> list[dict[str, Any]]:
        result = _get("splits", **self.params)
        entries = result.get("splits")
        if not isinstance(entries, list) or not entries:
            raise ValueError("The Dataset Viewer has no available splits for this dataset.")
        splits = {}
        for item in entries:
            if not isinstance(item, dict) or item.get("dataset") != self.params["dataset"]:
                raise ValueError("Unexpected dataset in the Viewer catalog.")
            config, split = item.get("config"), item.get("split")
            if not all(isinstance(part, str) and part for part in (config, split)):
                raise ValueError("Invalid configuration or split in the Viewer catalog.")
            name = f"{quote(config, safe='')}/{quote(split, safe='')}"
            splits[name] = (config, split)
        self._splits = splits
        return [
            {
                "name": name,
                "path": [name],
                "metadata": {"_source_name": name, "description": f"{config} / {split}"},
            }
            for name, (config, split) in splits.items()
            if not table_filter or table_filter.casefold() in name.casefold()
        ]

    def fetch_data_as_arrow(
        self,
        source_table: str,
        import_options: dict[str, Any] | None = None,
    ) -> pa.Table:
        opts = import_options or {}
        if any(opts.get(key) for key in ("filters", "source_filters", "sort_columns")):
            raise ValueError("Import rows in source order, then filter or sort locally.")
        size = min(int(opts.get("size", MAX_IMPORT_ROWS)), MAX_IMPORT_ROWS)
        if size <= 0:
            raise ValueError("Select a positive number of rows.")
        if not self._splits:
            self.list_tables()
        if source_table not in self._splits:
            raise SourceTableMissing("Choose an available configuration/split from the dataset catalog.")
        config, split = self._splits[source_table]
        rows = []
        features = None
        target = size
        total = None
        while len(rows) < target:
            offset = len(rows)
            length = min(_PAGE_ROWS, target - offset)
            page = _get("rows", **self.params, config=config, split=split, offset=offset, length=length)
            count = page.get("num_rows_total")
            entries = page.get("rows")
            if page.get("partial") or type(count) is not int or count < 0 or not isinstance(entries, list):
                raise ValueError("Incomplete Dataset Viewer response. Try a fully available split.")
            if total is None:
                total, features = count, page.get("features")
                target = min(size, total)
                if target > _MAX_ROWS:
                    raise ValueError(f"Select at most {_MAX_ROWS:,} rows for a Viewer import.")
                if not isinstance(features, list) or not features:
                    raise ValueError("Missing Viewer column definitions.")
                names = [f.get("name") for f in features if isinstance(f, dict)]
                if (
                    len(names) != len(features)
                    or not all(isinstance(n, str) and n for n in names)
                    or len(set(names)) != len(names)
                ):
                    raise ValueError("Invalid Viewer column definitions.")
                # Validate the selection before paging or converting unused columns.
                selected = apply_import_projection(pa.table({name: [] for name in names}), opts).column_names
            elif count != total or page.get("features") != features:
                raise ValueError("Dataset changed during import. Refresh the catalog and try again.")
            if len(entries) != min(length, total - offset):
                raise ValueError("Incomplete Viewer page. No rows were imported.")
            for entry in entries:
                if (
                    not isinstance(entry, dict)
                    or entry.get("row_idx") != len(rows)
                    or not isinstance(entry.get("row"), dict)
                ):
                    raise ValueError("Unexpected Viewer row or page order.")
                truncated = entry.get("truncated_cells") or []
                if not isinstance(truncated, list) or any(
                    name not in names or name in selected for name in truncated
                ):
                    raise ValueError(
                        "The Viewer truncated cells. Exclude the affected columns and try again."
                    )
                rows.append(entry["row"])
        self._last_total_rows = total
        # Use the declared columns even if early records have missing values or the split is empty.
        return pa.table({name: [row.get(name) for row in rows] for name in selected})
