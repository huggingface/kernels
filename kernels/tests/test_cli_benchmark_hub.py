import json
from types import SimpleNamespace

import pytest
import yaml

from kernels._internals.cli import benchmark_hub
from kernels._internals.cli.benchmark_results import FIELDS, SCHEMA_VERSION, dataset_features, records_to_jsonl


def _record(**extra):
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": "0123456789abcdef",
        "timestamp": "2026-12-01T19:02:33+00:00",
        "repo_id": "kernels-community/relu",
        "revision": "v1",
        "benchmark": "ReluBenchmark",
        "workload": "small",
        "wall_median_ms": 1.0,
        **extra,
    }


class FakeApi:
    def __init__(self, has_card=False):
        self.has_card = has_card
        self.repos = []
        self.commits = []

    def create_repo(self, repo_id, **kwargs):
        self.repos.append((repo_id, kwargs))

    def file_exists(self, repo_id, filename, **kwargs):
        return self.has_card

    def create_commit(self, repo_id, operations, **kwargs):
        self.commits.append((repo_id, operations, kwargs))
        return SimpleNamespace(commit_url=f"https://huggingface.co/datasets/{repo_id}/commit/abc")

    def uploaded(self):
        (_, operations, _) = self.commits[-1]
        return {op.path_in_repo: op.path_or_fileobj for op in operations}


def _rows(data):
    return [json.loads(line) for line in data.decode().splitlines()]


def _card_metadata(card):
    return yaml.safe_load(card.split("---\n")[1])


def test_dataset_features_match_fields():
    features = {f["name"]: f for f in dataset_features()}
    assert list(features) == list(FIELDS)
    assert features["params"] == {"name": "params", "dtype": "string"}
    assert features["wall_samples_ms"] == {"name": "wall_samples_ms", "list": "float64"}


def test_runs_from_different_backends_have_same_columns():
    """A CPU or MPS run has no device timings, its rows must still have every column."""
    cpu = _record(backend="CPU", wall_samples_ms=[1.0, 1.1])
    cuda = _record(
        run_id="fedcba9876543210",
        backend="CUDA 13.0",
        device_median_ms=0.5,
        device_samples_ms=[0.5, 0.6],
        params={"shape": [64, 64], "dtype": "float16"},
        hardware={"sm": "9.0"},
    )
    [cpu_row] = _rows(records_to_jsonl([cpu]))
    [cuda_row] = _rows(records_to_jsonl([cuda]))

    assert list(cpu_row) == list(cuda_row) == list(FIELDS)
    assert cpu_row["device_samples_ms"] is None
    assert cuda_row["device_samples_ms"] == [0.5, 0.6]
    assert json.loads(cuda_row["params"]) == {"dtype": "float16", "shape": [64, 64]}


def test_run_path():
    records = [_record(gpu="NVIDIA H100 80GB HBM3", backend="CUDA 13.0")]
    assert (
        benchmark_hub.run_path(records)
        == "data/kernels-community--relu/20261201T190233Z-nvidia-h100-80gb-hbm3-01234567.jsonl"
    )
    # Without a GPU, the run is stored by its backend.
    records = [_record(gpu="N/A", backend="CPU")]
    assert benchmark_hub.run_path(records).endswith("-cpu-01234567.jsonl")
    # A local checkout is stored by its directory name, wherever it is pushed from.
    records = [_record(repo_id="/tmp/tmpb4nwbvwg/relu", revision="local")]
    assert benchmark_hub.run_path(records).startswith("data/local--relu/")


def test_push_records_one_commit_with_card():
    api = FakeApi()
    records = [_record(), _record(workload="large"), _record(run_id="fedcba9876543210")]
    paths, _ = benchmark_hub.push_records("my-org/benchmarks", records, api=api)

    assert api.repos == [("my-org/benchmarks", {"repo_type": "dataset", "private": True, "exist_ok": True})]
    assert len(api.commits) == 1
    uploaded = api.uploaded()
    assert len(paths) == 2 and set(uploaded) == {*paths, "README.md"}
    assert len(_rows(uploaded[paths[0]])) == 2
    card = uploaded["README.md"].decode()
    metadata = _card_metadata(card)
    assert metadata["configs"][0]["data_files"] == [{"split": "train", "path": "data/**/*.jsonl"}]
    assert metadata["dataset_info"]["features"] == dataset_features()
    assert 'load_dataset("my-org/benchmarks"' in card


def test_push_records_keeps_existing_card():
    api = FakeApi(has_card=True)
    benchmark_hub.push_records("my-org/benchmarks", [_record()], private=False, api=api)
    assert "README.md" not in api.uploaded()
    assert api.repos[0][1]["private"] is False


def test_dataset_card_loads_mixed_runs(tmp_path):
    datasets = pytest.importorskip("datasets")

    cpu = _record(backend="CPU")
    cuda = _record(run_id="fedcba9876543210", backend="CUDA 13.0", device_samples_ms=[0.5], params={"n": 1})
    for record in (cpu, cuda):
        path = tmp_path / benchmark_hub.run_path([record])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(records_to_jsonl([record]))
    (tmp_path / "README.md").write_text(benchmark_hub.dataset_card("my-org/benchmarks"))

    ds = datasets.load_dataset(str(tmp_path), split="train", cache_dir=str(tmp_path / "cache"))
    assert ds.num_rows == 2 and list(ds.features) == list(FIELDS)
    assert sorted(ds["device_samples_ms"], key=bool) == [None, [0.5]]
