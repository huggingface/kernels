"""Push benchmark records to a Hugging Face Hub dataset.

Every run is stored as a separate Parquet file, so that runs pushed
concurrently (e.g. from CI on different GPUs) never conflict:

    data/<org>--<kernel>/<timestamp>-<device>-<run id>.parquet

All files share the schema from `benchmark_results.arrow_schema`, so runs from
different backends (e.g. with or without device timings) load as one table.
"""

import re
import sys
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any

from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError
from huggingface_hub.utils import validate_repo_id

from kernels._internals.cli.benchmark_results import normalize_record, read_records, records_to_parquet

DATASET_CARD = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/**/*.parquet
tags:
- kernels
- benchmark
---

# Kernel benchmarks

Benchmark results recorded with
[`kernels benchmark`](https://huggingface.co/docs/kernels/cli-benchmark).
Every row is one workload of one benchmark run, rows of the same run share a
`run_id`. `params` and `hardware` are JSON strings.

```python
import pandas as pd

df = pd.read_parquet("hf://datasets/{repo_id}/data/")
```
"""


def is_hub_repo_id(repo_id: str | None) -> bool:
    if not repo_id or repo_id.count("/") != 1 or repo_id.startswith((".", "/")):
        return False
    try:
        validate_repo_id(repo_id)
    except ValueError:
        return False
    return True


def run_dir(repo_id: str | None) -> str:
    """Directory in the dataset that holds the runs of a kernel."""
    if is_hub_repo_id(repo_id):
        assert repo_id is not None
        return "data/" + repo_id.replace("/", "--")
    # A local checkout, store it by its directory name.
    return "data/local--" + _slug(PurePath(repo_id or "unknown").name)


def run_path(records: list[dict[str, Any]]) -> str:
    first = normalize_record(records[0])
    timestamp = datetime.fromisoformat(first["timestamp"]) if first["timestamp"] else datetime.now(timezone.utc)
    where = _slug(_device(first))
    run_id = (first["run_id"] or "")[:8]
    return f"{run_dir(first['repo_id'])}/{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{where}-{run_id}.parquet"


def group_runs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        runs.setdefault(record["run_id"] or "", []).append(record)
    return runs


def push_records(
    dataset_repo: str,
    records: list[dict[str, Any]],
    *,
    private: bool = True,
    api: Any = None,
) -> tuple[list[str], str]:
    """Push records to a dataset in one commit, one file per run, creating the dataset if needed.

    Returns the paths of the runs in the dataset and the commit URL.
    """
    if not records:
        raise ValueError("No benchmark records to push")
    records = [normalize_record(r) for r in records]
    if api is None:
        from kernels._internals.hf_hub import _get_hf_api

        api = _get_hf_api()

    runs = group_runs(records)
    operations = [CommitOperationAdd(run_path(run), records_to_parquet(run)) for run in runs.values()]
    paths = [op.path_in_repo for op in operations]

    api.create_repo(dataset_repo, repo_type="dataset", private=private, exist_ok=True)
    if not api.file_exists(dataset_repo, "README.md", repo_type="dataset"):
        card = DATASET_CARD.replace("{repo_id}", dataset_repo).encode()
        operations.append(CommitOperationAdd("README.md", card))
    info = api.create_commit(
        dataset_repo,
        operations,
        repo_type="dataset",
        commit_message=_commit_message(runs),
    )
    return paths, info.commit_url


def push_or_exit(dataset_repo: str, records: list[dict[str, Any]], *, private: bool) -> list[str]:
    try:
        paths, commit_url = push_records(dataset_repo, records, private=private)
    except (HfHubHTTPError, LocalTokenNotFoundError) as e:
        raise SystemExit(f"Error: could not push to {dataset_repo}: {e}") from e
    for path in paths:
        print(f"Pushed {path}", file=sys.stderr)
    print(f"Commit: {commit_url}", file=sys.stderr)
    return paths


def apply_overrides(
    records: list[dict[str, Any]],
    *,
    record_as: str | None = None,
) -> list[dict[str, Any]]:
    """Set the kernel (`<repo id>[@<revision>]`), e.g. for records of a local checkout."""
    repo_id = revision = None
    if record_as is not None:
        repo_id, _, revision = record_as.partition("@")
        if not is_hub_repo_id(repo_id):
            raise SystemExit(f"Error: --record-as must be <org>/<name>[@<revision>], got: {record_as}")
    updated = []
    for record in records:
        record = dict(record)
        if repo_id is not None:
            record["repo_id"] = repo_id
            if revision:
                record["revision"] = revision
        updated.append(record)
    return updated


def push_files(
    dataset_repo: str,
    files: list[str],
    *,
    record_as: str | None = None,
    private: bool = True,
) -> None:
    check_dataset_repo(dataset_repo)
    try:
        records = [r for f in files for r in read_records(f)]
    except (OSError, ValueError) as e:
        raise SystemExit(f"Error: {e}") from e
    records = apply_overrides(records, record_as=record_as)
    for record in records:
        if not is_hub_repo_id(record["repo_id"]):
            print(
                f"Warning: {record['repo_id']} is a local path, use --record-as <org>/<name>@<revision>"
                " to record the kernel it was built from",
                file=sys.stderr,
            )
            break
    push_or_exit(dataset_repo, records, private=private)


def check_dataset_repo(dataset_repo: str) -> None:
    if not is_hub_repo_id(dataset_repo):
        raise SystemExit(f"Error: expected a dataset repo id (<org>/<name>), got: {dataset_repo}")


def _commit_message(runs: dict[str, list[dict[str, Any]]]) -> str:
    first = next(iter(runs.values()))[0]
    where = _device(first)
    if len(runs) == 1:
        return f"Add benchmark run of {first['repo_id']}@{first['revision']} on {where}"
    return f"Add {len(runs)} benchmark runs from {where}"


def _device(record: dict[str, Any]) -> str:
    """The GPU the run used, or the backend for runs without a GPU."""
    if record["gpu"] and record["gpu"] != "N/A":
        return record["gpu"]
    return record["backend"] or "unknown"


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-").lower() or "unknown"
