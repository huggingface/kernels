import hashlib
import importlib.util
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub.dataclasses import strict
from huggingface_hub.utils import disable_progress_bars

from kernels._internals.backends import _backend
from kernels._internals.benchmark import Benchmark
from kernels._internals.cli.benchmark_compare import DEFAULT_THRESHOLD
from kernels._internals.cli.benchmark_compare import report as compare_report
from kernels._internals.cli.benchmark_gpu_state import gpu_telemetry
from kernels._internals.cli.benchmark_results import build_records, read_records, write_records
from kernels._internals.hf_hub import _get_hf_api

logger = logging.getLogger(__name__)

# Calls captured in one CUDA graph, which spreads the replay overhead over several calls, as in a model's graph.
GRAPH_CALLS = 10
# Backends whose torch device can time with events.
DEVICE_TIMING_BACKENDS = {"cuda", "rocm", "xpu"}

MISSING_DEPS: list[str] = []

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    MISSING_DEPS.append("torch")

try:
    from tabulate import tabulate
except ImportError:
    tabulate = None  # type: ignore[assignment]
    MISSING_DEPS.append("tabulate")


def _percentile(sorted_data: list[float], p: float) -> float:
    n = len(sorted_data)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_data[0]
    idx = (n - 1) * p / 100.0
    lower = int(idx)
    upper = min(lower + 1, n - 1)
    weight = idx - lower
    return sorted_data[lower] * (1 - weight) + sorted_data[upper] * weight


def _calculate_iqr_and_outliers(
    times_ms: list[float],
) -> tuple[float, float, float, int]:
    sorted_times = sorted(times_ms)
    q1 = _percentile(sorted_times, 25)
    q3 = _percentile(sorted_times, 75)
    iqr = q3 - q1

    # Outliers are values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = sum(1 for t in times_ms if t < lower_bound or t > upper_bound)

    return q1, q3, iqr, outliers


@strict
@dataclass
class Stats:
    """Statistics of the per-call samples of one clock, in ms."""

    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    q1_ms: float  # 25th percentile
    q3_ms: float  # 75th percentile
    iqr_ms: float  # Interquartile range (Q3 - Q1)
    outliers: int  # Count of outliers (outside Q1-1.5*IQR to Q3+1.5*IQR)
    samples_ms: list[float]

    def validate_timing_range(self):
        if self.min_ms > self.max_ms:
            raise ValueError(f"min_ms ({self.min_ms}) must be <= max_ms ({self.max_ms})")


def compute_stats(samples_ms: list[float]) -> Stats:
    if not samples_ms:
        raise ValueError("no samples")
    mean_ms = sum(samples_ms) / len(samples_ms)
    variance = sum((t - mean_ms) ** 2 for t in samples_ms) / len(samples_ms)
    sorted_samples = sorted(samples_ms)
    q1, q3, iqr, outliers = _calculate_iqr_and_outliers(samples_ms)
    return Stats(
        mean_ms=mean_ms,
        median_ms=_percentile(sorted_samples, 50),
        std_ms=variance**0.5,
        min_ms=sorted_samples[0],
        max_ms=sorted_samples[-1],
        q1_ms=q1,
        q3_ms=q3,
        iqr_ms=iqr,
        outliers=outliers,
        samples_ms=samples_ms,
    )


@strict
@dataclass
class TimingResults:
    iterations: int
    wall: Stats  # Host clock per call, including the launch
    ref_wall: Stats | None = None  # Same, for the `verify_*` reference
    device: Stats | None = None  # Device events per call, None where unsupported
    ref_device: Stats | None = None
    verified: bool | None = None  # None = no verify fn, True = passed, False = failed
    timing_mode: str = "eager"  # "eager" or "cuda_graph"
    params: dict[str, Any] | None = None
    gpu_state: dict[str, Any] | None = None
    hardware: dict[str, Any] | None = None

    def validate_iterations(self):
        if self.iterations <= 0:
            raise ValueError(f"iterations must be > 0, got {self.iterations}")

    @property
    def wall_speedup(self) -> float | None:
        """Reference median over kernel median, or None without a reference."""
        return _speedup(self.wall, self.ref_wall)

    @property
    def device_speedup(self) -> float | None:
        return None if self.device is None else _speedup(self.device, self.ref_device)


@strict
@dataclass
class MachineInfo:
    gpu: str
    backend: str
    pytorch_version: str
    os: str
    cpu: str
    gpu_cores: int | None = None
    gpu_config: dict[str, Any] | None = None
    hardware: dict[str, Any] | None = None


@strict
@dataclass
class BenchmarkResult:
    timing_results: dict[str, TimingResults]  # workload name -> timing
    machine_info: MachineInfo
    kernel_commit_sha: str
    benchmark_script_path: str
    benchmark_script_sha: str | None = None


def _speedup(kernel: Stats, ref: Stats | None) -> float | None:
    if ref is None or kernel.median_ms <= 0:
        return None
    return ref.median_ms / kernel.median_ms


def _print_results_table(results: dict[str, TimingResults], show_stats: bool = False) -> None:
    # Parse workload names into (class, method) tuples
    parsed: list[tuple[str, str, str]] = []  # (full_name, class_name, method_name)
    for name in sorted(results.keys()):
        if "." in name:
            cls, method = name.rsplit(".", 1)
        else:
            cls, method = "", name
        parsed.append((name, cls, method))

    # Check if we have any ref times to show
    has_ref = any(results[name].ref_wall is not None for name in results)
    has_device = show_stats and any(results[name].device is not None for name in results)

    headers = ["Benchmark", "Workload", "N"]
    if has_ref:
        headers.append("Speedup")
    headers.append("Wall(ms)")
    if show_stats:
        headers += ["Mean(ms)", "Std(ms)", "Min(ms)", "Max(ms)", "IQR(ms)", "Outliers"]
    if has_ref:
        headers.append("Ref(ms)")
    if has_device:
        headers.append("Device(ms)")
        if has_ref:
            headers += ["Ref device(ms)", "Device speedup"]
    headers.append("Match")

    rows = []
    for full_name, cls, method in parsed:
        t = results[full_name]
        w = t.wall
        row: list[Any] = [cls, method, t.iterations]
        if has_ref:
            s = t.wall_speedup
            row.append(f"{s:.2f}x" if s is not None else "")
        row.append(f"{w.median_ms:.4f}")
        if show_stats:
            row += [
                f"{w.mean_ms:.4f}",
                f"{w.std_ms:.4f}",
                f"{w.min_ms:.4f}",
                f"{w.max_ms:.4f}",
                f"{w.iqr_ms:.4f}",
                w.outliers,
            ]
        if has_ref:
            row.append(f"{t.ref_wall.median_ms:.4f}" if t.ref_wall is not None else "")
        if has_device:
            row.append(f"{t.device.median_ms:.4f}" if t.device is not None else "")
            if has_ref:
                ds = t.device_speedup
                row.append(f"{t.ref_device.median_ms:.4f}" if t.ref_device is not None else "")
                row.append(f"{ds:.2f}x" if ds is not None else "")
        row.append("✓" if t.verified else ("✗" if t.verified is False else "·"))
        rows.append(row)

    print(file=sys.stderr)
    print(tabulate(rows, headers=headers, tablefmt="simple_outline"), file=sys.stderr)

    # Print statistical significance analysis if we have ref times
    if show_stats and has_ref:
        print(file=sys.stderr)
        for full_name, cls, method in parsed:
            w, ref = results[full_name].wall, results[full_name].ref_wall
            if ref is None or w.mean_ms <= 0:
                continue

            # 95% confidence interval: mean ± 1.96 * (std / sqrt(n))
            n = len(w.samples_ms)
            margin = 1.96 * w.std_ms / (n**0.5)
            ci_lower = w.mean_ms - margin
            ci_upper = w.mean_ms + margin

            mean_speedup = ref.mean_ms / w.mean_ms
            # Statistically significant if kernel's upper CI bound < ref mean
            significant = ci_upper < ref.mean_ms

            if significant:
                print(
                    f"  {method}: mean {mean_speedup:.2f}x faster (95% CI: {ci_lower:.4f}-{ci_upper:.4f}ms vs ref {ref.mean_ms:.4f}ms) ✓ significant",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  {method}: mean {mean_speedup:.2f}x faster (95% CI: {ci_lower:.4f}-{ci_upper:.4f}ms vs ref {ref.mean_ms:.4f}ms)",
                    file=sys.stderr,
                )

    print(file=sys.stderr)


def _get_macos_chip() -> str | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def _get_macos_gpu() -> tuple[str | None, int | None]:
    try:
        import ctypes
        from ctypes import POINTER, byref, c_char_p, c_int, c_int64, c_uint32, c_void_p

        iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

        iokit.IOServiceMatching.restype = c_void_p
        iokit.IOServiceMatching.argtypes = [c_char_p]
        iokit.IOServiceGetMatchingServices.restype = c_int
        iokit.IOServiceGetMatchingServices.argtypes = [
            c_uint32,
            c_void_p,
            POINTER(c_uint32),
        ]
        iokit.IOIteratorNext.restype = c_uint32
        iokit.IOIteratorNext.argtypes = [c_uint32]
        iokit.IOObjectRelease.restype = c_int
        iokit.IOObjectRelease.argtypes = [c_uint32]
        iokit.IORegistryEntryCreateCFProperty.restype = c_void_p
        iokit.IORegistryEntryCreateCFProperty.argtypes = [
            c_uint32,
            c_void_p,
            c_void_p,
            c_uint32,
        ]

        cf.CFStringCreateWithCString.restype = c_void_p
        cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
        cf.CFStringGetCString.restype = c_int
        cf.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_int, c_uint32]
        cf.CFNumberGetValue.restype = c_int
        cf.CFNumberGetValue.argtypes = [c_void_p, c_int, c_void_p]
        cf.CFRelease.restype = None
        cf.CFRelease.argtypes = [c_void_p]

        kCFStringEncodingUTF8 = 0x08000100
        kCFNumberSInt64Type = 4

        matching = iokit.IOServiceMatching(b"AGXAccelerator")
        if not matching:
            return None, None

        iterator = c_uint32()
        if iokit.IOServiceGetMatchingServices(0, matching, byref(iterator)) != 0:
            return None, None

        service = iokit.IOIteratorNext(iterator.value)
        if not service:
            iokit.IOObjectRelease(iterator.value)
            return None, None

        model, cores = None, None

        # Get model name
        key = cf.CFStringCreateWithCString(None, b"model", kCFStringEncodingUTF8)
        if key:
            prop = iokit.IORegistryEntryCreateCFProperty(service, key, None, 0)
            if prop:
                buf = ctypes.create_string_buffer(128)
                if cf.CFStringGetCString(prop, buf, 128, kCFStringEncodingUTF8):
                    model = buf.value.decode()
                cf.CFRelease(prop)
            cf.CFRelease(key)

        # Get GPU core count
        key = cf.CFStringCreateWithCString(None, b"gpu-core-count", kCFStringEncodingUTF8)
        if key:
            prop = iokit.IORegistryEntryCreateCFProperty(service, key, None, 0)
            if prop:
                num = c_int64()
                if cf.CFNumberGetValue(prop, kCFNumberSInt64Type, byref(num)):
                    cores = num.value
                cf.CFRelease(prop)
            cf.CFRelease(key)

        iokit.IOObjectRelease(service)
        iokit.IOObjectRelease(iterator.value)
        return model, cores
    except (OSError, AttributeError):
        return None, None


def collect_machine_info() -> MachineInfo:
    gpu = "N/A"
    gpu_cores = None
    config, hardware = None, None
    backend_type = "N/A"
    pytorch_version = "N/A"
    system = platform.system()
    os_info = f"{system} {platform.release()}"
    cpu = platform.processor() or platform.machine() or "Unknown"

    if system == "Darwin":
        cpu = _get_macos_chip() or cpu
        macos_gpu, macos_cores = _get_macos_gpu()
        gpu = macos_gpu or gpu
        gpu_cores = macos_cores

    if TORCH_AVAILABLE:
        pytorch_version = torch.__version__
        backend_name = _backend().name
        if backend_name in {"cuda", "rocm"}:
            gpu = torch.cuda.get_device_name(0)
            # ROCm uses the CUDA API but has torch.version.hip
            if hasattr(torch.version, "hip") and torch.version.hip:
                rocm_version = getattr(torch.version, "rocm", None) or torch.version.hip
                backend_type = f"ROCm {rocm_version}"
            else:
                backend_type = f"CUDA {torch.version.cuda}" if torch.version.cuda else "CUDA"
            config, hardware = gpu_telemetry(backend_name).read_config()
        elif backend_name == "xpu":
            gpu = torch.xpu.get_device_name(0)
            backend_type = "XPU"
        elif backend_name == "metal":
            macos_gpu, macos_cores = _get_macos_gpu()
            gpu = macos_gpu or "Apple MPS"
            gpu_cores = macos_cores
            backend_type = "MPS"
        elif backend_name == "cann":
            backend_type = "NPU"
        else:
            backend_type = "CPU"

    return MachineInfo(
        gpu=gpu,
        gpu_cores=gpu_cores,
        backend=backend_type,
        pytorch_version=pytorch_version,
        os=os_info,
        cpu=cpu,
        gpu_config=config,
        hardware=hardware or None,
    )


def get_kernel_sha_from_build_name(kernel: Any) -> str:
    ops_name = kernel.__name__
    # Format is <name>_<sha>, extract the last part after underscore
    sha = ops_name.rsplit("_", 1)[-1]
    return sha


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def run_benchmark_class(
    benchmark_cls: type[Benchmark],
    iterations: int,
    warmup: int,
    repo_id: str,
    is_local: bool,
    revision: str,
) -> tuple[dict[str, TimingResults], str]:
    results = {}

    # Find all benchmark_* methods
    benchmark_methods = [
        name for name in dir(benchmark_cls) if name.startswith("benchmark_") and callable(getattr(benchmark_cls, name))
    ]

    if not benchmark_methods:
        raise RuntimeError(f"No benchmark_* methods found in {benchmark_cls.__name__}")

    # Load kernel once for all workloads
    from kernels import get_kernel, get_local_kernel

    if is_local:
        kernel = get_local_kernel(Path(repo_id))
    else:
        kernel = get_kernel(repo_id, revision=revision)

    kernel_sha = get_kernel_sha_from_build_name(kernel)
    backend_name = _backend().name
    # Map backend names to torch device names
    device_map = {
        "rocm": "cuda",
        "metal": "mps",
        "cann": "npu",
    }
    device = device_map.get(backend_name, backend_name)
    print(f"  Running {benchmark_cls.__name__} on {device}", file=sys.stderr)

    use_cuda_graph = benchmark_cls.cuda_graph and backend_name in {"cuda", "rocm"}
    time_device = backend_name in DEVICE_TIMING_BACKENDS
    if benchmark_cls.cuda_graph and not use_cuda_graph:
        print(f"  Warning: CUDA graphs are not supported on {device}, timing eagerly", file=sys.stderr)
    telemetry = gpu_telemetry(backend_name)

    for method_name in benchmark_methods:
        workload_name = method_name.replace("benchmark_", "")

        # Create fresh instance for each workload
        instance = benchmark_cls()
        instance.kernel = kernel
        instance.device = device

        # Apply seed for reproducibility
        if instance.seed is not None:
            torch.manual_seed(instance.seed)
            random.seed(instance.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(instance.seed)

        # Run setup (workload-specific if available, else default)
        setup_name = f"setup_{workload_name}"
        setup_fn = getattr(instance, setup_name, None)
        if setup_fn is not None:
            setup_fn()
        else:
            instance.setup()

        benchmark_fn = getattr(instance, method_name)
        verify_name = f"verify_{workload_name}"
        verify_fn = getattr(instance, verify_name, None)

        # Run verification and time reference if verify exists
        verified: bool | None = None
        ref_times_ms: list[float] | None = None
        if verify_fn is not None:
            benchmark_fn()  # Populate output
            _synchronize()
            verify_result = verify_fn()
            _synchronize()

            verified = torch.allclose(instance.out, verify_result, atol=1e-2)
            if not verified:
                raise RuntimeError(f"Verification failed for {workload_name}")

        # The kernel and its reference are timed the same way, so that the speedup compares like with like.
        timed_fn, ref_fn, calls = benchmark_fn, verify_fn, 1
        if use_cuda_graph:
            try:
                timed_fn = _capture_cuda_graph(benchmark_fn, GRAPH_CALLS)
                ref_fn = _capture_cuda_graph(verify_fn, GRAPH_CALLS) if verify_fn is not None else None
                calls = GRAPH_CALLS
            except Exception as e:
                print(
                    f"  Warning: could not capture {workload_name} in a CUDA graph, timing eagerly: {e}",
                    file=sys.stderr,
                )
                timed_fn, ref_fn = benchmark_fn, verify_fn

        ref_times_ms = _time_fn(ref_fn, iterations, warmup, calls) if ref_fn is not None else None
        times_ms = _time_fn(timed_fn, iterations, warmup, calls)
        # Sample while the GPU is still under load.
        state, hardware = telemetry.sample_state()
        # A separate pass, so that recording events does not change the wall time.
        device_ms, ref_device_ms = None, None
        if time_device:
            ref_device_ms = _time_fn_device(ref_fn, iterations, device, calls) if ref_fn is not None else None
            device_ms = _time_fn_device(timed_fn, iterations, device, calls)
        results[workload_name] = TimingResults(
            iterations=iterations,
            wall=compute_stats(times_ms),
            ref_wall=compute_stats(ref_times_ms) if ref_times_ms else None,
            device=compute_stats(device_ms) if device_ms else None,
            ref_device=compute_stats(ref_device_ms) if ref_device_ms else None,
            verified=verified,
            timing_mode="cuda_graph" if calls > 1 else "eager",
            params=instance.params,
            gpu_state=state,
            hardware=hardware or None,
        )

    return results, kernel_sha


def _capture_cuda_graph(fn: Any, calls: int) -> Any:
    """Capture `calls` back-to-back calls of `fn`, like a kernel runs in a model's graph."""
    # Warm up on a side stream so that lazy initialization is not captured.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    return graph.replay


def _time_fn(fn: Any, iterations: int, warmup: int, calls: int = 1) -> list[float]:
    """Run `fn` `warmup` times, then return `iterations` wall-clock samples in ms per call.

    `fn` makes `calls` calls per invocation (a CUDA graph replay), and each sample is divided by it.
    """
    for _ in range(warmup):
        fn()
        _synchronize()

    times_ms = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        _synchronize()
        end = time.perf_counter_ns()
        times_ms.append((end - start) / 1e6 / calls)
    return times_ms


def _time_fn_device(fn: Any, iterations: int, device: str, calls: int = 1) -> list[float]:
    """Return `iterations` device-clock samples in ms per call, `fn` must already be warm.

    The time between events recorded before and after `fn` on the current stream.
    This is the GPU's view: it leaves out the launch, but includes any idle time between the kernels `fn` launches.
    """
    start = torch.Event(device=device, enable_timing=True)
    end = torch.Event(device=device, enable_timing=True)
    times_ms = []
    for _ in range(iterations):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end) / calls)
    return times_ms


def discover_benchmark_classes(script_path: Path, cwd: Path) -> list[type[Benchmark]]:
    spec = importlib.util.spec_from_file_location("benchmark_module", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load benchmark script: {script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_module"] = module

    old_cwd = os.getcwd()
    os.chdir(cwd)
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)

    # Find all Benchmark subclasses defined in this script (not imported)
    classes = []
    for name in dir(module):
        obj = getattr(module, name)
        if (
            isinstance(obj, type)
            and issubclass(obj, Benchmark)
            and obj is not Benchmark
            and obj.__module__ == "benchmark_module"  # Only classes defined in script
        ):
            classes.append(obj)

    return classes


def discover_benchmark_scripts(
    repo_id: str,
    benchmarks_dir: Path,
) -> list[Path]:
    """
    Discover all benchmark scripts in the benchmarks directory.

    Returns:
        List of benchmark script paths
    """
    if not benchmarks_dir.exists() or not benchmarks_dir.is_dir():
        print(f"Error: No benchmarks directory found in '{repo_id}'", file=sys.stderr)
        sys.exit(1)

    scripts = sorted(benchmarks_dir.glob("benchmark*.py"))
    if not scripts:
        print(
            f"Error: No benchmark scripts found in '{repo_id}/benchmarks'",
            file=sys.stderr,
        )
        sys.exit(1)

    return scripts


def run_benchmark_script(
    script_path: Path,
    iterations: int,
    warmup: int,
    cwd: Path,
    repo_id: str,
    is_local: bool,
    revision: str,
) -> tuple[dict[str, TimingResults], str]:
    print(f"Running {script_path.name}...", file=sys.stderr)

    classes = discover_benchmark_classes(script_path, cwd)
    if not classes:
        raise RuntimeError(f"No Benchmark subclasses found in {script_path}")

    machine_info = collect_machine_info()
    gpu_cores_str = f" ({machine_info.gpu_cores} cores)" if machine_info.gpu_cores else ""
    print(file=sys.stderr)
    print(f"  GPU      {machine_info.gpu}{gpu_cores_str}", file=sys.stderr)
    print(f"  CPU      {machine_info.cpu}", file=sys.stderr)
    print(f"  OS       {machine_info.os}", file=sys.stderr)
    print(f"  PyTorch  {machine_info.pytorch_version}", file=sys.stderr)
    print(file=sys.stderr)

    all_results = {}
    kernel_sha = ""
    for cls in classes:
        results, kernel_sha = run_benchmark_class(
            cls,
            iterations=iterations,
            warmup=warmup,
            repo_id=repo_id,
            is_local=is_local,
            revision=revision,
        )
        for name, timing in results.items():
            all_results[f"{cls.__name__}.{name}"] = timing
    return all_results, kernel_sha


def run_benchmark(
    repo_id: str,
    branch: str | None,
    version: int | None,
    iterations: int = 100,
    warmup: int = 10,
    output: str | None = None,
    print_json: bool = False,
    baseline: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    fail_on_regression: bool = False,
    show_stats: bool = False,
    push_to_hub: str | None = None,
    public: bool = False,
    benchmarks: str | None = None,
) -> BenchmarkResult:
    if MISSING_DEPS:
        print(
            f"Error: Missing dependencies for benchmark: {', '.join(MISSING_DEPS)}",
            file=sys.stderr,
        )
        print("Install with: pip install 'kernels[benchmark]'", file=sys.stderr)
        sys.exit(1)

    # Read the baseline first, so that a bad path fails before benchmarking.
    baseline_records = read_records(baseline) if baseline else None
    if push_to_hub:
        from kernels._internals.cli import benchmark_hub
        from kernels._internals.cli.benchmark_results import _import_pyarrow

        benchmark_hub.check_dataset_repo(push_to_hub)
        try:
            _import_pyarrow()
        except ImportError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    # Suppress progress bars for cleaner output (files are often cached)
    disable_progress_bars()

    repo_id_path = Path(repo_id)

    if repo_id_path.is_absolute():
        is_local = repo_id_path.exists()
    else:
        is_local = (Path.cwd() / repo_id_path).exists()
        repo_id_path = Path.cwd() / repo_id_path

    if is_local:
        if repo_id.count("/") == 1 and not repo_id.startswith(("./", "../")):
            logger.warning(
                f"'{repo_id}' exists locally but looks like a repo_id. Use './{repo_id}' to be explicit.",
                stacklevel=2,
            )
        branch = "local"
        version = None

    # Requires either branch or version or parses from repo_id
    if branch is None and version is None:
        if "@" not in repo_id:
            print("Error: must specify either branch or version", file=sys.stderr)
            sys.exit(1)

        # Parse from repo_id
        repo_id, rev = repo_id.split("@", 1)

        if rev.startswith("v") and rev[1:].isdigit():
            version = int(rev[1:])
        elif rev.isdigit():
            print("Error: version must be prefixed with 'v'", file=sys.stderr)
            sys.exit(1)
        else:
            branch = rev

    # Move version or branch into revision
    revision = f"v{version}" if version is not None else branch
    assert revision is not None  # Guaranteed by parsing logic above

    if benchmarks is not None:
        repo_path = Path(benchmarks).resolve().parent
        benchmarks_dir = Path(benchmarks).resolve()
    elif is_local:
        repo_path = repo_id_path.resolve()
        benchmarks_dir = repo_path / "benchmarks"
    else:
        print(f"Downloading {repo_id}@{revision}...", file=sys.stderr)
        repo_path = Path(
            str(
                # Only the benchmark scripts are needed, the kernel itself is
                # loaded (for the current variant only) by the runner.
                _get_hf_api().snapshot_download(
                    repo_id=repo_id,
                    repo_type="kernel",
                    revision=revision,
                    allow_patterns=["benchmarks/**"],
                )
            )
        )
        benchmarks_dir = repo_path / "benchmarks"

    scripts = discover_benchmark_scripts(repo_id, benchmarks_dir)

    timing_results: dict[str, TimingResults] = {}
    kernel_sha = ""
    for script_path in scripts:
        try:
            results, kernel_sha = run_benchmark_script(
                script_path,
                iterations=iterations,
                warmup=warmup,
                cwd=repo_path,
                repo_id=repo_id,
                is_local=is_local,
                revision=revision,
            )
            timing_results.update(results)
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)

    # Print results table
    _print_results_table(timing_results, show_stats=show_stats)

    # Store relative path for the result
    script_rel_path = "benchmarks"

    # Compute combined SHA256 of all benchmark scripts for reproducibility
    hasher = hashlib.sha256()
    for script_path in scripts:
        hasher.update(script_path.read_bytes())
    script_sha = hasher.hexdigest()

    # Show identifiers
    print(f"Kernel: {kernel_sha[:7]}  Benchmark: {script_sha[:7]}", file=sys.stderr)

    machine_info = collect_machine_info()

    result = BenchmarkResult(
        timing_results=timing_results,
        machine_info=machine_info,
        kernel_commit_sha=kernel_sha,
        benchmark_script_path=script_rel_path,
        benchmark_script_sha=script_sha,
    )

    records = build_records(
        timing_results,
        machine_info,
        repo_id=repo_id,
        revision=revision,
        kernel_sha=kernel_sha,
        benchmark_sha=script_sha,
        warmup=warmup,
    )

    if output:
        write_records(output, records)
        print(f"Results saved to: {output}", file=sys.stderr)

    if print_json:
        for record in records:
            print(json.dumps(record))

    if push_to_hub:
        try:
            benchmark_hub.push_or_exit(push_to_hub, records, private=not public)
        except SystemExit:
            if not output:
                fallback = f"kernels-benchmark-{records[0]['run_id'][:8]}.jsonl"
                write_records(fallback, records)
                print(
                    f"Results saved to: {fallback}, retry with: kernels benchmark-push {push_to_hub} {fallback}",
                    file=sys.stderr,
                )
            raise

    if baseline_records is not None:
        compare_report(
            baseline_records,
            records,
            threshold=threshold,
            fail_on_regression=fail_on_regression,
        )

    return result
