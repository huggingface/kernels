import argparse
import sys
from pathlib import Path
from typing import Literal

from huggingface_hub.utils._parsing import parse_duration

from kernels._internals.cli.cache import print_cached_kernels
from kernels._internals.cli.describe_api import print_kernel_api
from kernels._internals.cli.download import download_kernels
from kernels._internals.cli.info import print_kernel_info
from kernels._internals.cli.lock import lock_kernels
from kernels._internals.cli.variants import print_kernel_variants
from kernels._internals.cli.verify_signature import verify_signature


def main():
    parser = argparse.ArgumentParser(prog="kernel", description="Manage compute kernels")
    subparsers = parser.add_subparsers(required=True)

    cache_parser = subparsers.add_parser("cache", help="Inspect cached kernels")
    cache_subparsers = cache_parser.add_subparsers(required=True)
    cache_ls_parser = cache_subparsers.add_parser("ls", help="List cached kernel versions and their build variants")
    cache_ls_parser.add_argument("--cache-dir", type=Path, help="Inspect a specific cache directory")
    cache_ls_parser.add_argument("--json", action="store_true", help="Print cached kernel information as JSON")
    cache_ls_parser.add_argument("--show-warnings", action="store_true", help="Show details of cache inconsistencies")
    cache_ls_parser.add_argument(
        "--no-truncate", action="store_true", help="Display full values regardless of terminal width"
    )
    cache_ls_parser.set_defaults(func=kernel_cache_ls)

    check_parser = subparsers.add_parser("check", help="Check a kernel for compliance")
    check_parser.add_argument("repo_id", type=str, nargs="?")
    check_parser.set_defaults(func=_check_moved)

    download_parser = subparsers.add_parser("download", help="Download locked kernels")
    download_parser.add_argument(
        "project_dir",
        type=Path,
        help="The project directory",
    )
    download_parser.add_argument(
        "--all-variants",
        action="store_true",
        help="Download all build variants of the kernel",
    )
    download_parser.set_defaults(func=download_kernels)

    info_parser = subparsers.add_parser("info", help="Describe a kernel")
    info_parser.add_argument(
        "kernel",
        type=str,
        help="The kernel repo ID or a local path to a kernel repository",
    )
    info_parser.add_argument(
        "--revision",
        type=str,
        help="The kernel revision (branch, tag, or commit). Cannot be used together with --version.",
    )
    info_parser.add_argument(
        "--version",
        type=int,
        help="The kernel version. Cannot be used together with --revision.",
    )
    info_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the kernel information as JSON",
    )
    info_parser.add_argument(
        "--dep-tree",
        action="store_true",
        help="Show kernel dependencies as an ASCII tree (a nested object with --json)",
    )
    info_parser.set_defaults(func=kernel_info)

    describe_api_parser = subparsers.add_parser("describe-api", help="List a kernel's public functions and layers")
    describe_api_parser.add_argument("kernel", help="The kernel repo ID or a local kernel directory")
    api_selection = describe_api_parser.add_mutually_exclusive_group()
    api_selection.add_argument("--revision", help="The kernel revision (branch, tag, or commit; Hub only)")
    api_selection.add_argument("--version", type=int, help="The kernel version (default: latest version; Hub only)")
    describe_api_parser.add_argument("--json", action="store_true", help="Print the full symbol information as JSON")
    describe_api_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow kernels from untrusted publishers (Hub only; disabled by default)",
    )
    describe_api_parser.set_defaults(func=kernel_api)

    variants_parser = subparsers.add_parser("variants", help="Show kernel build variants and compatibility decisions")
    variants_parser.add_argument("repo_id", type=str, help="The kernel repo ID")
    variants_selection = variants_parser.add_mutually_exclusive_group()
    variants_selection.add_argument(
        "--all-versions",
        action="store_true",
        help="Show variants for all versions (default: latest version only)",
    )
    variants_selection.add_argument(
        "--version", type=_variant_version, help="Show variants for an integer kernel version or 'latest'"
    )
    variants_selection.add_argument("--revision", type=str, help="Show variants for a branch, tag, or commit")
    variants_parser.add_argument(
        "--only-compatible", action="store_true", help="Only show variants compatible with the current system"
    )
    variants_parser.add_argument(
        "--json", action="store_true", help="Print build variants and compatibility decisions as JSON"
    )
    variants_parser.set_defaults(func=kernel_variants)

    lock_parser = subparsers.add_parser("lock", help="Lock kernel revisions")
    lock_parser.add_argument(
        "project_dir",
        type=Path,
        help="The project directory",
    )
    lock_parser.set_defaults(func=lock_kernels)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark a kernel",
    )
    benchmark_parser.add_argument(
        "repo_id",
        type=str,
        help="Kernel repo ID (e.g., kernels-community/activation)",
    )
    benchmark_parser.add_argument("--branch", type=str, help="Kernel branch to benchmark")
    benchmark_parser.add_argument("--version", type=int, help="Kernel version to benchmark")
    benchmark_parser.add_argument(
        "--flavor",
        action="append",
        help="Submit a Hugging Face Job on this hardware flavor. Repeat --flavor to select multiple flavors.",
    )
    benchmark_parser.add_argument(
        "--timeout",
        type=_job_timeout,
        metavar="DURATION",
        help="Maximum runtime for each Hugging Face Job, e.g. 300 (seconds), 5m, or 1h. Requires --flavor.",
    )
    benchmark_parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save results as JSON Lines, one record per workload (loadable with `datasets`)",
    )
    benchmark_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the result records as JSON Lines to stdout (in addition to the table)",
    )
    benchmark_parser.add_argument("--iterations", type=int, default=100)
    benchmark_parser.add_argument("--warmup", type=int, default=10)
    benchmark_parser.add_argument(
        "--show-stats",
        action="store_true",
        help="Also show mean, std, min, max, IQR, outliers and confidence intervals",
    )
    benchmark_parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Compare against a previous run saved with `--output <file>.jsonl`",
    )
    benchmark_parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        metavar="DATASET_REPO",
        help="Push the results to a Hub dataset, created as a private dataset if it does not exist",
    )
    benchmark_parser.add_argument(
        "--public",
        action="store_true",
        help="Create the dataset as a public dataset if it does not exist",
    )
    _add_compare_arguments(benchmark_parser)
    benchmark_parser.set_defaults(func=run_benchmark)

    benchmark_compare_parser = subparsers.add_parser(
        "benchmark-compare",
        help="Compare two benchmark runs saved with `kernels benchmark --output <file>.jsonl`",
    )
    benchmark_compare_parser.add_argument("base", type=str, help="Results of the base run (.jsonl)")
    benchmark_compare_parser.add_argument("new", type=str, help="Results of the new run (.jsonl)")
    _add_compare_arguments(benchmark_compare_parser)
    benchmark_compare_parser.set_defaults(func=run_benchmark_compare)

    verify_signature_parser = subparsers.add_parser(
        "verify-signature",
        help="Verify the signature of a kernel",
    )
    verify_signature_parser.add_argument(
        "--all-variants",
        action="store_true",
        help="Download all build variants of the kernel",
    )
    verify_signature_parser.add_argument("--filter-unsigned", action="store_true", help="Skip unsigned variants")
    verify_signature_parser.add_argument(
        "--filter-no-digest",
        action="store_true",
        help="Skip variants without a digest in the metadata",
    )
    verify_signature_parser.add_argument("repo_id", type=str, help="The kernel repo ID")
    verify_signature_parser.add_argument("version", type=int, help="Kernel version to verify")
    verify_signature_parser.set_defaults(func=verify_signature)

    args = parser.parse_args()
    args.func(args)


def _job_timeout(value: str) -> int:
    try:
        seconds = parse_duration(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a duration such as 300, 5m, or 1h") from None
    if seconds <= 0:
        raise argparse.ArgumentTypeError("the job timeout must be positive")
    return seconds


def _variant_version(value: str) -> int | Literal["latest"]:
    if value == "latest":
        return "latest"
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("version must be an integer or 'latest'") from None


def kernel_info(args):
    print_kernel_info(
        args.kernel,
        revision=args.revision,
        version=args.version,
        json_output=args.json,
        dep_tree=args.dep_tree,
    )


def kernel_cache_ls(args):
    print_cached_kernels(
        cache_dir=args.cache_dir,
        json_output=args.json,
        show_warnings=args.show_warnings,
        no_truncate=args.no_truncate,
    )


def kernel_api(args):
    print_kernel_api(
        args.kernel,
        revision=args.revision,
        version=args.version,
        json_output=args.json,
        trust_remote_code=args.trust_remote_code,
    )


def kernel_variants(args):
    print_kernel_variants(
        args.repo_id,
        all_versions=args.all_versions,
        only_compatible=args.only_compatible,
        version=args.version,
        revision=args.revision,
        json_output=args.json,
    )


def _check_moved(_args):
    print(
        "`kernels check` has moved to `kernel-builder check-abi`",
        file=sys.stderr,
    )
    sys.exit(1)


def _add_compare_arguments(parser):
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Relative change of the median that counts as faster/slower (default: 0.05)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with a non-zero status when a workload got slower",
    )


def run_benchmark_compare(args):
    from kernels._internals.cli import benchmark_compare

    benchmark_compare.run_compare(
        args.base,
        args.new,
        threshold=args.threshold,
        fail_on_regression=args.fail_on_regression,
    )


def run_benchmark(args):
    if args.flavor:
        from kernels._internals.cli.benchmark_jobs import submit_benchmark_jobs

        submit_benchmark_jobs(args)
        return

    if args.timeout is not None:
        raise SystemExit("--timeout requires --flavor to submit a Hugging Face Job.")

    from kernels._internals.cli import benchmark

    benchmark.run_benchmark(
        baseline=args.baseline,
        threshold=args.threshold,
        fail_on_regression=args.fail_on_regression,
        repo_id=args.repo_id,
        branch=args.branch,
        version=args.version,
        iterations=args.iterations,
        warmup=args.warmup,
        output=args.output,
        print_json=args.json,
        show_stats=args.show_stats,
        push_to_hub=args.push_to_hub,
        public=args.public,
    )
