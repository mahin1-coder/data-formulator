# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Exercise the opt-in Viewer plugin using the same discovery path as the app."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import requests
from data_formulator import data_loader

pytestmark = [pytest.mark.backend]

_DATASET = "example/flowers"
_PLUGIN = Path(__file__).resolve().parents[3] / "examples/plugins/huggingface_data_loader.py"


def test_huggingface_example_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("DF_ALLOW_PLUGINS", "1")
    monkeypatch.setattr(data_loader, "PLUGIN_DIR", str(tmp_path))
    monkeypatch.setattr(data_loader, "_plugins_loaded", False)
    for name in ("DATA_LOADERS", "PLUGIN_LOADERS", "DISABLED_LOADERS", "PLUGIN_ERRORS"):
        monkeypatch.setattr(data_loader, name, getattr(data_loader, name).copy())
    monkeypatch.setattr(
        requests.Session, "request", lambda *a, **k: pytest.fail("network access on discovery")
    )
    monkeypatch.setitem(sys.modules, "df_plugin_huggingface", None)

    data_loader.load_plugins()
    assert "huggingface" not in data_loader.get_available_loaders()
    if _PLUGIN.exists():
        shutil.copyfile(_PLUGIN, tmp_path / _PLUGIN.name)
    monkeypatch.setattr(data_loader, "_plugins_loaded", False)
    data_loader.load_plugins()
    assert "huggingface" in data_loader.get_available_loaders(), data_loader.DISABLED_LOADERS.get(
        "huggingface"
    )
    cls = data_loader.get_available_loaders()["huggingface"]
    assert issubclass(cls, data_loader.ExternalDataLoader)
    assert cls.identity_params() == ["dataset"]
    assert cls.query_capabilities()["aggregate_loading"] == "unsupported"
    assert cls({"dataset": _DATASET}).get_safe_params() == {"dataset": _DATASET}


@pytest.fixture
def viewer(monkeypatch):
    """Capture prepared requests without allowing network access."""
    from urllib.parse import parse_qsl, urlsplit

    calls, replies = [], []

    def send(self, request, **kwargs):
        endpoint = urlsplit(request.url)
        assert endpoint.scheme == "https" and endpoint.netloc == "datasets-server.huggingface.co"
        assert request.method == "GET" and kwargs["allow_redirects"] is False
        assert kwargs["stream"] and 0 < kwargs["timeout"] <= 30
        assert "Authorization" not in request.headers and not self.trust_env
        calls.append((endpoint.path, dict(parse_qsl(endpoint.query))))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code = reply if isinstance(reply, int) else 200
        response._content = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr(data_loader, "DATA_LOADERS", {})
    monkeypatch.setattr(data_loader, "PLUGIN_LOADERS", {})
    monkeypatch.setitem(sys.modules, "df_plugin_huggingface", None)
    data_loader._load_plugin_file(_PLUGIN)
    cls = data_loader.get_available_loaders()["huggingface"]
    return cls({"dataset": _DATASET}), calls, replies


def _catalog():
    return {"splits": [{"dataset": _DATASET, "config": cfg, "split": "train"} for cfg in ("a", "b/c")]}


def _page(start, n, total):
    return {
        "num_rows_total": total,
        "partial": False,
        "features": [{"name": "id"}, {"name": "label"}, {"name": "extra"}],
        "rows": [
            {
                "row_idx": i,
                "truncated_cells": [],
                "row": {"id": i, "label": i % 3, **({"extra": {"rank": i}} if i else {})},
            }
            for i in range(start, start + n)
        ],
    }


def test_split_identity_and_filter(viewer):
    loader, calls, replies = viewer
    replies.extend([_catalog(), _catalog(), _page(0, 1, 1)])
    assert [node.name for node in loader.ls()] == ["a/train", "b%2Fc/train"]
    assert [t["name"] for t in loader.list_tables("B%2f")] == ["b%2Fc/train"]
    with pytest.raises(LookupError):
        loader.fetch_data_as_arrow("unknown/train")
    assert calls == [("/splits", {"dataset": _DATASET})] * 2
    loader.fetch_data_as_arrow("b%2Fc/train", {"size": 1})
    assert calls[-1] == (
        "/rows",
        {"dataset": _DATASET, "config": "b/c", "split": "train", "offset": "0", "length": "1"},
    )


@pytest.mark.parametrize("total,size", [(0, 1), (1, 100), (100, 100), (101, 101), (101, 1000), (10000, 101)])
def test_bounded_ordered_arrow_pages(viewer, total, size):
    loader, calls, replies = viewer
    count = min(total, size)
    replies.extend([_catalog(), _page(0, min(count, 100), total)])
    if count > 100:
        replies.append(_page(100, count - 100, total))
    table = loader.fetch_data_as_arrow("a/train", {"size": size, "columns": ["extra", "id", "label"]})
    assert table.column_names == ["extra", "id", "label"]
    assert table["id"].to_pylist() == list(range(count))
    assert table["label"].to_pylist() == [i % 3 for i in range(count)]
    assert table["extra"].to_pylist() == [({"rank": i} if i else None) for i in range(count)]
    pages = [(int(params["offset"]), int(params["length"])) for path, params in calls if path == "/rows"]
    assert pages == [(0, min(100, size))] + ([(100, count - 100)] if count > 100 else [])
    assert not replies


def test_agent_preview_and_projection(viewer):
    loader, _, replies = viewer
    page = _page(0, 5, 30)
    page["rows"][0]["row"]["long_text"] = "w" * 250
    page["features"].append({"name": "long_text"})
    replies.extend([_catalog(), page, _page(0, 1, 1)])
    preview = loader.preview_data("a/train", {"columns": ["id", "long_text"]}, purpose="agent")
    assert preview["row_count"] == 5 and preview["total_row_count"] == 30
    assert preview["inspection"]["values_truncated"]
    with pytest.raises(ValueError, match="Unknown projected columns"):
        loader.fetch_data_as_arrow("a/train", {"columns": ["missing"]})


@pytest.mark.parametrize(
    "reply",
    [
        401,
        403,
        404,
        429,
        503,
        302,
        b"not JSON",
        [],
        {"splits": []},
        pytest.param(b"x" * (4 * 1024 * 1024 + 1), id="oversized"),
    ],
)
def test_viewer_errors_are_not_empty_catalogs(viewer, reply):
    loader, calls, replies = viewer
    replies.append(reply)
    with pytest.raises(ValueError):
        loader.list_tables()
    assert len(calls) == 1


@pytest.mark.parametrize(
    "problem", ["empty", "changed", "schema", "order", "partial", "truncated", "timeout"]
)
def test_bad_second_page_never_returns_partial_data(viewer, problem):
    loader, calls, replies = viewer
    page = _page(100, 1, 101)
    if problem == "empty":
        page["rows"] = []
    elif problem == "changed":
        page["num_rows_total"] = 102
    elif problem == "schema":
        page["features"][1]["name"] = "new_label"
    elif problem == "order":
        page["rows"][0]["row_idx"] = 0
    elif problem == "partial":
        page["partial"] = True
    elif problem == "truncated":
        page["rows"][0]["truncated_cells"] = ["id"]
    else:
        page = requests.Timeout()
    replies.extend([_catalog(), _page(0, 100, 101), page])
    with pytest.raises((ValueError, requests.Timeout)):
        loader.fetch_data_as_arrow("a/train")
    assert len(calls) == 3


def test_limits_and_unsupported_options(viewer):
    loader, calls, replies = viewer
    for invalid_id in ("", "https://example.org/x", "extra/name/path"):
        with pytest.raises(ValueError):
            type(loader)({"dataset": invalid_id})
    for options in ({"size": 0}, {"filters": ["a"]}, {"sort_columns": ["id"]}):
        with pytest.raises(ValueError):
            loader.fetch_data_as_arrow("a/train", options)
    assert not calls
    replies.extend([_catalog(), _page(0, 100, 1001)])
    with pytest.raises(ValueError, match="1,000"):
        loader.fetch_data_as_arrow("a/train")
    assert len(calls) == 2


def test_catalog_rejects_a_split_for_another_dataset(viewer):
    loader, calls, replies = viewer
    catalog = _catalog()
    catalog["splits"][0]["dataset"] = "other/flowers"
    replies.append(catalog)
    with pytest.raises(ValueError, match="Unexpected dataset"):
        loader.list_tables()
    assert calls == [("/splits", {"dataset": _DATASET})]


def test_cancellation_during_download(viewer, monkeypatch):
    from threading import Event

    from data_formulator.data_loader.query_runtime import QueryCancelled, cancellation

    loader, calls, replies = viewer
    signal = Event()

    def chunks(self, chunk_size):
        yield b'{"splits":'
        signal.set()
        yield b"[]}"

    monkeypatch.setattr(requests.Response, "iter_content", chunks)
    replies.append(_catalog())
    token = cancellation.set(signal)
    try:
        with pytest.raises(QueryCancelled):
            loader.list_tables()
    finally:
        cancellation.reset(token)
    assert len(calls) == 1


def test_only_truncated_selected_values_block_import(viewer):
    loader, _, replies = viewer
    page = _page(0, 1, 1)
    page["rows"][0]["truncated_cells"] = ["extra"]
    replies.extend([_catalog(), page, page])
    with pytest.raises(ValueError, match="truncated"):
        loader.fetch_data_as_arrow("a/train", {"columns": ["extra"]})
    complete = loader.fetch_data_as_arrow("a/train", {"columns": ["label", "id"]})
    assert complete.to_pydict() == {"label": [0], "id": [0]}
