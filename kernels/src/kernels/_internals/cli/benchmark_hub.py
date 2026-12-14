"""Push benchmark records to a Hugging Face Hub dataset.

Every run is stored as a separate JSON Lines file, so that runs pushed
concurrently (e.g. from CI on different GPUs) never conflict:

    data/<org>--<kernel>/<timestamp>-<device>-<run id>.jsonl

The dataset card declares the schema from `benchmark_results.dataset_features`,
so runs from different backends (e.g. with or without device timings) load as one table.
"""

import re
import sys
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any

import yaml
from huggingface_hub import CommitOperationAdd
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError
from huggingface_hub.utils import validate_repo_id

from kernels._internals.cli.benchmark_results import dataset_features, normalize_record, records_to_jsonl

DATASET_CARD = """---
{metadata}---

# Kernel benchmarks

Benchmark results recorded with
[`kernels benchmark`](https://huggingface.co/docs/kernels/cli-benchmark).
Every row is one workload of one benchmark run, rows of the same run share a
`run_id`. `params` and `hardware` are JSON strings.

```python
from datasets import load_dataset

ds = load_dataset("{repo_id}", split="train")
```
"""


def dataset_card(repo_id: str) -> str:
    metadata = {
        "configs": [{"config_name": "default", "data_files": [{"split": "train", "path": "data/**/*.jsonl"}]}],
        "dataset_info": {"features": dataset_features()},
        "tags": ["kernels", "benchmark"],
    }
    return DATASET_CARD.format(metadata=yaml.safe_dump(metadata, sort_keys=False), repo_id=repo_id)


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
    return f"{run_dir(first['repo_id'])}/{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{where}-{run_id}.jsonl"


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
    operations = [CommitOperationAdd(run_path(run), records_to_jsonl(run)) for run in runs.values()]
    paths = [op.path_in_repo for op in operations]

    api.create_repo(dataset_repo, repo_type="dataset", private=private, exist_ok=True)
    if not api.file_exists(dataset_repo, "README.md", repo_type="dataset"):
        operations.append(CommitOperationAdd("README.md", dataset_card(dataset_repo).encode()))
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
