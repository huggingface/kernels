# kernels benchmark

Use `kernels benchmark` to run benchmark scripts shipped with a kernel
repository.

The command:

- Downloads the kernel repo at a specific **branch** or **version**
- Runs all `benchmarks/benchmark*.py` scripts
- Times each `benchmark_*` workload and prints a results table
- Optionally saves results as JSON Lines records

## Installation

Install the benchmark dependencies to run workloads locally.

```bash
uv pip install 'kernels[benchmark]' # or pip install 'kernels[benchmark]'
```

## Example

```bash
kernels benchmark kernels-community/activation --version 1
```

Example output:

```text
Downloading kernels-community/activation@v1...
Running benchmark.py...

  GPU      NVIDIA GeForce RTX 4090
  CPU      x86_64
  OS       Linux 6.12.63
  PyTorch  2.14.0+cu130

  Running SiluWorkloads on cuda
  Running SiluWorkloadsGraph on cuda

┌────────────────────┬────────────────────┬─────┬───────────┬────────────┬───────────┬─────────┐
│ Benchmark          │ Workload           │   N │ Speedup   │   Wall(ms) │   Ref(ms) │ Match   │
├────────────────────┼────────────────────┼─────┼───────────┼────────────┼───────────┼─────────┤
│ SiluWorkloads      │ qwen3_0_6b_decode  │ 100 │ 2.05x     │     0.006  │    0.0123 │ ✓       │
│ SiluWorkloads      │ qwen3_0_6b_prefill │ 100 │ 1.50x     │     0.0207 │    0.0311 │ ✓       │
│ SiluWorkloads      │ qwen3_32b_decode   │ 100 │ 1.09x     │     0.0113 │    0.0123 │ ✓       │
│ SiluWorkloads      │ qwen3_32b_prefill  │ 100 │ 1.69x     │     0.3476 │    0.5864 │ ✓       │
│ SiluWorkloads      │ qwen3_8b_decode    │ 100 │ 1.52x     │     0.0078 │    0.0119 │ ✓       │
│ SiluWorkloads      │ qwen3_8b_prefill   │ 100 │ 1.70x     │     0.1706 │    0.2902 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_0_6b_decode  │ 100 │ 1.32x     │     0.0017 │    0.0023 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_0_6b_prefill │ 100 │ 1.44x     │     0.0152 │    0.0218 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_32b_decode   │ 100 │ 0.35x     │     0.0065 │    0.0023 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_32b_prefill  │ 100 │ 1.67x     │     0.341  │    0.5685 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_8b_decode    │ 100 │ 0.62x     │     0.0037 │    0.0023 │ ✓       │
│ SiluWorkloadsGraph │ qwen3_8b_prefill   │ 100 │ 1.70x     │     0.165  │    0.2813 │ ✓       │
└────────────────────┴────────────────────┴─────┴───────────┴────────────┴───────────┴─────────┘

Kernel: cedce2e  Benchmark: dc8eb09
```

Times are medians of the wall time per call, and `Speedup` is the reference
median divided by the kernel median. This benchmark script defines its benchmark
twice, the second time with `cuda_graph = True`, so that each workload is timed
both eagerly and in a CUDA graph (see
[Writing Benchmark Scripts](#writing-benchmark-scripts)).

Pass `--show-stats` to also show the mean, standard deviation, min, max, IQR and
outlier count of each workload, a 95% confidence interval for the mean, and the
device time (see below).

## Usage

You must specify which revision to benchmark, either via flags or with `@...` in
the repo id:

```bash
kernels benchmark <repo_id> --version <N>
kernels benchmark <repo_id> --branch <name>
kernels benchmark <repo_id>@v<N>
kernels benchmark <repo_id>@<branch>
```

## Examples

Benchmark a tagged kernel version:

```bash
kernels benchmark kernels-community/activation --version 1
```

Equivalent shorthand:

```bash
kernels benchmark kernels-community/activation@v1
```

Benchmark a branch:

```bash
kernels benchmark kernels-community/activation --branch main
```

Tune warmup and iteration count:

```bash
kernels benchmark kernels-community/activation@v1 --warmup 20 --iterations 200
```

Save results to a file:

```bash
kernels benchmark kernels-community/activation@v1 --output results.jsonl
```

Benchmark a local kernel checkout (must contain `benchmarks/`):

```bash
kernels benchmark ./my_kernel
```

## Running on Hugging Face Jobs

Use `--flavor` to submit a public Hub kernel to Hugging Face Jobs. Log in with
`hf auth login` using a token with permission to run Jobs. List available
hardware with `hf jobs hardware`. Each selected flavor starts a billable job.
See the [HF Jobs guide](https://huggingface.co/docs/huggingface_hub/guides/jobs)
for hardware and billing details.

```bash
kernels benchmark kernels-community/activation@v1 --flavor l4x1 --timeout 45m
```

Use `--timeout` to set the maximum runtime of each job. A plain integer is in
seconds, and a suffix such as `m` or `h` specifies minutes or hours. Omit the
flag to use the HF Jobs default.

Repeat `--flavor` to run the same workloads on several hardware flavors. Include
`--json` to make the workload records available in each job's logs.

```bash
kernels benchmark --flavor l4x1 --flavor a10g-small --flavor h200 \
  kernels-community/activation@v1 --warmup 20 --iterations 200 --json
```

The command prints a URL for each job and exits after submission. The job
installs the benchmark dependencies on the worker. Released versions use the
same `kernels` version on the worker and the submitting machine. Development
versions install the runner from the upstream `main` branch.

### Fetching results

Open a job URL to see its results table, or use the ID at the end of the URL
with `hf jobs logs <job_id>`. To watch the benchmark as it runs, use
`hf jobs logs --follow <job_id>`.

For a job submitted with `--json`, wait for it to finish successfully and use
`jq` to extract the workload records from the logs. For example, to save the L4
run on your machine:

```bash
job_id="<L4 job ID>"
hf jobs wait "$job_id" && hf jobs logs "$job_id" \
  | jq -Rce 'fromjson? | objects | select(has("run_id") and has("workload"))' > l4x1.jsonl
```

Use each flavor's job ID and a separate filename when fetching multiple runs.
These files have the same format as a local `kernels benchmark --output` file.

## Output

- By default, a table is printed (timings in ms).
- `--output <file>.jsonl` writes one record per workload as JSON Lines.
- `--json` prints the same records to stdout.
- `--push-to-hub <dataset>` pushes the records to a Hub dataset, see
  [Pushing results to the Hub](#pushing-results-to-the-hub).

### Result records

Each JSON Lines record is a flat row that describes one workload of one run:
what was benchmarked (`repo_id`, `revision`, `kernel_sha`, `benchmark_sha`,
`benchmark`, `workload`, `params`), where (`gpu`, `backend`, `cpu`, `os`,
`torch_version`, `kernels_version`, `driver_version`, `gpu_max_clock_mhz`,
`gpu_power_limit_w`), how (`iterations`, `warmup`, `timing_mode`), the GPU state
during the workload (`gpu_clock_mhz`, `gpu_mem_clock_mhz`, `gpu_power_draw_w`,
`gpu_temperature_c`, `gpu_throttled`, `hardware`), and the results (`verified`,
`wall_speedup`, `device_speedup` and the timing statistics). Records from one
run share a `run_id`.

Timing statistics are named `[ref_]<clock>_<stat>`. The `ref_` prefix marks the
`verify_*` reference, the clock is `wall` or `device`, and every combination has
the same statistics: `mean_ms`, `median_ms`, `std_ms`, `min_ms`, `max_ms`,
`q1_ms`, `q3_ms`, `iqr_ms`, `outliers`, and the raw `samples_ms`. For example
`wall_median_ms` is the kernel's median wall time and `ref_device_median_ms` the
reference's median device time. The `device` fields are `null` on devices
without timing events.

`params` (set by the benchmark) and `hardware` (vendor-specific, with a `vendor`
key) are JSON objects whose keys differ between benchmarks and vendors. Every
other field is present in every record, `null` when unknown.

Because every record is self-contained, files from many runs can be concatenated
and loaded as a single table, for example with pandas:

```python
import glob

import pandas as pd

df = pd.concat(pd.read_json(f, lines=True) for f in glob.glob("results/*.jsonl"))
```

### GPU conditions

Clocks, power limits and throttling affect timings, but `kernels benchmark` does
not change them. They are recorded instead, so that they can be taken into
account when comparing runs. They are collected with `nvidia-smi` on NVIDIA GPUs
and `amd-smi` on AMD GPUs, and are `null` on other devices. To get more stable
results, lock them yourself before benchmarking, e.g.:

```bash
sudo nvidia-smi --lock-gpu-clocks=2520,2520
sudo nvidia-smi --power-limit=400
```

## Comparing runs

Save a run as JSON Lines and pass it as a baseline to a later run, for example
to check whether a kernel or builder change affected performance:

```bash
kernels benchmark ./my_kernel --output base.jsonl
# ... make changes and rebuild ...
kernels benchmark ./my_kernel --baseline base.jsonl
```

This compares the kernel against an earlier run of itself. `Speedup` in the
results table is different: it compares the kernel against its `verify_*`
reference in the same run.

Two saved runs can also be compared directly:

```bash
kernels benchmark-compare base.jsonl new.jsonl
```

Workloads are compared by their median time. A workload is reported as faster or
slower only when its median changed by more than `--threshold` (default `0.05`,
i.e. 5%) _and_ the interquartile ranges of the two runs do not overlap. A
warning is printed when the runs were made on a different GPU, backend, PyTorch
version, driver version, or power limit. A note is printed for workloads whose
`params` or timing mode differ, and for changed workloads whose sampled clock or
power draw differ.

Use `--fail-on-regression` to exit with a non-zero status when any workload got
slower, which is useful in CI.

## Pushing results to the Hub

Push the results of a run to a Hub dataset, e.g. to collect runs from several
machines in one place:

```bash
kernels benchmark kernels-community/activation@v1 --push-to-hub my-org/kernel-benchmarks
```

The dataset is created as a private dataset if it does not exist, pass
`--public` to create a public one. Pushing requires a token with write access,
see `hf auth login`. If the push fails, the records are saved to the `--output`
file, or to `kernels-benchmark-<run id>.jsonl` when it is not set.

Every run is stored as a separate file, so runs pushed at the same time from
different machines do not conflict:

```
data/<org>--<kernel>/<timestamp>-<device>-<run id>.jsonl
```

`<device>` is the GPU the run used, or the backend (e.g. `cpu`) for runs without
a GPU. Every row has all the fields of a result record, and `params` and
`hardware` are stored as JSON strings. When the dataset has no dataset card yet,
one is added that configures `data/**/*.jsonl` as its data files and declares
the schema, so that runs from different devices (e.g. with and without device
timings) load as a single table in the dataset viewer and
`datasets.load_dataset`:

```python
from datasets import load_dataset

ds = load_dataset("my-org/kernel-benchmarks", split="train")
```

## Writing Benchmark Scripts

Benchmark scripts must live under `benchmarks/` in the kernel repository and
match `benchmark*.py`. Each script should define one or more subclasses of
`kernels.benchmark.Benchmark`.

Minimal example (`benchmarks/benchmark_activation.py`):

```python
import torch

from kernels.benchmark import Benchmark


class ActivationBenchmark(Benchmark):
    seed = 0

    def setup(self):
        self.x = torch.randn(128, 1024, device=self.device, dtype=torch.float16)
        self.out = torch.empty(128, 512, device=self.device, dtype=torch.float16)
        self.params = {"shape": list(self.x.shape), "dtype": self.x.dtype}  # optional

    def benchmark_silu_and_mul(self):
        self.kernel.silu_and_mul(self.out, self.x)

    def verify_silu_and_mul(self):
        # Return reference tensor; runner compares with self.out
        return torch.nn.functional.silu(self.x[..., :512]) * self.x[..., 512:]
```

The runner will:

- Set `self.device` to the device of the active backend (`cuda` on CUDA and
  ROCm, `xpu`, `mps` on Metal, `npu` on CANN), so scripts do not pick it
  themselves
- Call `setup()` once per workload (or `setup_<workload>()` if present)
- Warm up (`--warmup`)
- Time `benchmark_<workload>()` for `--iterations`
- If `verify_<workload>()` exists, check that outputs match
  (`torch.allclose(..., atol=1e-2)`) and show a speedup vs the reference
  computation (reference median / kernel median), timed with the same loop as
  the kernel
- Store `self.params`, if set, as the workload's `params`

Each iteration is timed with the host clock and a synchronize, so a sample is
the cost of one call, including its launch. This is the `wall` time.

On CUDA, ROCm and XPU, each workload and its reference are then timed again in a
separate pass with device events recorded before and after each call. This is
the `device` time: it leaves out the launch, but includes the time the device
waits between the kernels of a call. When the host cannot launch kernels as fast
as they run, as with eager calls of small kernels, the device waits for the host
and the device time is not much lower than the wall time. The events have a
resolution of about a microsecond, so the device IQR of small kernels is
often 0.

Set `cuda_graph = True` on a benchmark class to capture several calls of each
workload and of its reference in a CUDA graph and time its replays, which is how
a kernel runs in a model captured with CUDA graphs: the launch overhead is
removed and the replay overhead is spread over the calls. Replays are timed the
same way, and each sample is divided by the number of calls. To time a benchmark
both ways, subclass it:

```python
class SiluWorkloadsGraph(SiluWorkloads):
    cuda_graph = True
```

CUDA graphs are supported on CUDA and ROCm. Other devices, and workloads that
fail to capture, fall back to eager timing. The mode used is recorded as
`timing_mode`.

## Troubleshooting

- If the repo does not contain a `benchmarks/` directory (or no `benchmark*.py`
  files), the command exits with an error.
- If a benchmark script defines no `Benchmark` subclasses, the command exits
  with an error.
- If `verify_<workload>()` exists and the outputs do not match, the command
  exits with an error.
