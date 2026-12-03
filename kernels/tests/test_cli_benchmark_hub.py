import io
import json
import sys
from types import SimpleNamespace

import pytest

pq = pytest.importorskip("pyarrow.parquet")

from kernels._internals.cli import benchmark_hub  # noqa: E402
from kernels._internals.cli.benchmark_results import (  # noqa: E402
    FIELDS,
    SCHEMA_VERSION,
    arrow_schema,
    records_to_parquet,
    write_records,
)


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


def test_arrow_schema_matches_fields():
    schema = arrow_schema()
    assert schema.names == list(FIELDS)
    assert str(schema.field("params").type) == "string"
    assert str(schema.field("wall_samples_ms").type) == "list<item: double>"


def test_runs_from_different_backends_concatenate(tmp_path):
    """A CPU or MPS run has no device timings, the files must still load as one table."""
    import pyarrow.dataset as ds

    cpu = _record(backend="CPU", wall_samples_ms=[1.0, 1.1])
    cuda = _record(
        run_id="fedcba9876543210",
        backend="CUDA 13.0",
        device_median_ms=0.5,
        device_samples_ms=[0.5, 0.6],
        params={"shape": [64, 64], "dtype": "float16"},
        hardware={"sm": "9.0"},
    )
    (tmp_path / "cpu.parquet").write_bytes(records_to_parquet([cpu]))
    (tmp_path / "cuda.parquet").write_bytes(records_to_parquet([cuda]))

    for path in tmp_path.iterdir():
        assert pq.read_schema(path).remove_metadata() == arrow_schema().remove_metadata()
    table = ds.dataset(tmp_path, format="parquet").to_table()
    assert table.num_rows == 2
    rows = {r["backend"]: r for r in table.to_pylist()}
    assert rows["CPU"]["device_samples_ms"] is None
    assert rows["CUDA 13.0"]["device_samples_ms"] == [0.5, 0.6]
    assert json.loads(rows["CUDA 13.0"]["params"]) == {"dtype": "float16", "shape": [64, 64]}


def test_run_path():
    records = [_record(gpu="NVIDIA H100 80GB HBM3", backend="CUDA 13.0")]
    assert (
        benchmark_hub.run_path(records)
        == "data/kernels-community--relu/20261201T190233Z-nvidia-h100-80gb-hbm3-01234567.parquet"
    )
    # Without a GPU, the run is stored by its backend.
    records = [_record(gpu="N/A", backend="CPU")]
    assert benchmark_hub.run_path(records).endswith("-cpu-01234567.parquet")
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
    assert pq.read_table(io.BytesIO(uploaded[paths[0]])).num_rows == 2
    assert b"hf://datasets/my-org/benchmarks/data/" in uploaded["README.md"]


def test_push_records_keeps_existing_card():
    api = FakeApi(has_card=True)
    benchmark_hub.push_records("my-org/benchmarks", [_record()], private=False, api=api)
    assert "README.md" not in api.uploaded()
    assert api.repos[0][1]["private"] is False


def test_benchmark_push_cli(tmp_path, monkeypatch):
    from kernels._internals.cli import main

    write_records(tmp_path / "a.jsonl", [_record(repo_id="/tmp/x/relu", revision="local")])
    write_records(tmp_path / "b.jsonl", [_record(run_id="fedcba9876543210", repo_id="/tmp/x/relu")])
    api = FakeApi()
    monkeypatch.setattr("kernels._internals.hf_hub._get_hf_api", lambda: api)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kernels",
            "benchmark-push",
            "my-org/benchmarks",
            str(tmp_path / "a.jsonl"),
            str(tmp_path / "b.jsonl"),
            "--record-as",
            "kernels-community/relu@v1",
        ],
    )
    main()

    uploaded = api.uploaded()
    tables = [pq.read_table(io.BytesIO(data)) for path, data in uploaded.items() if path != "README.md"]
    assert len(tables) == 2
    for table in tables:
        row = table.to_pylist()[0]
        assert (row["repo_id"], row["revision"]) == ("kernels-community/relu", "v1")


def test_benchmark_push_rejects_bad_record_as(tmp_path):
    write_records(tmp_path / "a.jsonl", [_record()])
    with pytest.raises(SystemExit, match="record-as"):
        benchmark_hub.push_files("my-org/benchmarks", [str(tmp_path / "a.jsonl")], record_as="./relu")
