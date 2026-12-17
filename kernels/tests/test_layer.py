import copy
import logging
import pickle
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import torch
import torch.nn as nn
from huggingface_hub import HfApi, constants
from huggingface_hub.errors import HfHubHTTPError
from torch.nn import functional as F

from kernels import (
    CUDAProperties,
    Device,
    FuncRepository,
    KernelizedFunc,
    KernelizedLayer,
    KernelizedLayers,
    KernelizeFallback,
    LayerRepository,
    LocalFuncRepository,
    LocalLayerRepository,
    LockedFuncRepository,
    LockedLayerRepository,
    Mode,
    get_kernelized_layers,
    kernelize,
    register_kernel_mapping,
    use_kernel_forward_from_hub,
    use_kernel_mapping,
    use_kernelized_func,
)
from kernels._internals._versions import _cached_refs_dir
from kernels._internals.install import (
    install_kernel,
)
from kernels._internals.layer.layer import (
    _KERNEL_MAPPING,
    _validate_layer,
)
from kernels._rust import KernelDependency, KernelLock, KernelLocks, KernelVersion


@pytest.fixture
def local_kernel_path():
    # install_kernel only works with resolved revisions.
    return install_kernel("kernels-test/silu-and-mul", revision="v1")


kernel_layer_mapping = {
    "SiluAndMul": {
        Device(type="cuda"): LayerRepository(
            repo_id="kernels-test/silu-and-mul",
            layer_name="SiluAndMul",
            version=1,
        ),
    },
    "SiluAndMulNoCompile": {
        "cuda": LayerRepository(
            repo_id="kernels-test/op-without-fake-test",
            layer_name="SiluAndMul",
            revision="main",
        ),
        "rocm": LayerRepository(
            repo_id="kernels-test/op-without-fake-test",
            layer_name="SiluAndMul",
            revision="main",
        ),
    },
    "SiluAndMulStringDevice": {
        "cuda": LayerRepository(
            repo_id="kernels-test/silu-and-mul",
            layer_name="SiluAndMul",
            version=1,
        )
    },
    "LigerRMSNorm": {
        "xpu": LayerRepository(
            repo_id="kernels-community/liger_kernels",
            layer_name="LigerRMSNorm",  # Triton
            revision="main",
        )
    },
}

register_kernel_mapping(kernel_layer_mapping)


class RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        # Used to check that we called hub kernel.
        self.n_calls = 0
        self.weight = nn.Parameter(weight)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor):
        self.n_calls += 1
        var = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + self.variance_epsilon)
        return x_norm * self.weight


@use_kernel_forward_from_hub("LigerRMSNorm")
class RMSNormWithKernel(RMSNorm):
    pass


class ReLU(nn.Module):
    def __init__(self):
        super().__init__()
        # Used to check that we called hub kernel.
        self.n_calls = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.n_calls += 1
        return F.relu(input)


@use_kernel_forward_from_hub("ReLU")
class ReLUWithKernel(ReLU):
    pass


class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()
        # Used to check that we called hub kernel.
        self.n_calls = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.n_calls += 1
        d = input.shape[-1] // 2
        return F.silu(input[..., :d]) * input[..., d:]


@use_kernel_forward_from_hub("SiluAndMulNoCompile")
class SiluAndMulNoCompileKernel(SiluAndMul):
    pass


@use_kernel_forward_from_hub("SiluAndMul")
class SiluAndMulWithKernel(SiluAndMul):
    pass


@use_kernel_forward_from_hub("SiluAndMulStringDevice")
class SiluAndMulStringDevice(SiluAndMul):
    pass


@use_kernel_forward_from_hub("Linear")
class TorchLinearWithCounter(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Used to check that we called hub kernel.
        self.n_calls = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.n_calls += 1
        return super().forward(input)


def test_arg_kinds():
    @use_kernel_forward_from_hub("ArgKind")
    class ArgKind(nn.Module):
        def forward(
            self,
            arg1,
            arg2,
            *,
            kwarg1,
            kwarg2=42,
        ):
            return (arg1, arg2, kwarg1, kwarg2)

    arg_kind = ArgKind()
    assert arg_kind("foo", "bar", kwarg1="baz") == ("foo", "bar", "baz", 42)
    assert arg_kind("foo", "bar", kwarg1="baz", kwarg2=5) == ("foo", "bar", "baz", 5)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls", [SiluAndMulWithKernel, SiluAndMulStringDevice])
def test_hub_forward(cls):
    torch.random.manual_seed(0)

    silu_and_mul = SiluAndMul()
    X = torch.randn((32, 64), device="cuda")
    Y = silu_and_mul(X)

    silu_and_mul_with_kernel = kernelize(cls(), device="cuda", mode=Mode.INFERENCE)
    Y_kernel = silu_and_mul_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert silu_and_mul.n_calls == 1
    assert silu_and_mul_with_kernel.n_calls == 0


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls", [SiluAndMulWithKernel, SiluAndMulStringDevice])
def test_hub_func(cls):
    torch.random.manual_seed(0)

    silu_and_mul = SiluAndMul()
    X = torch.randn((32, 64), device="cuda")
    Y = silu_and_mul(X)

    # SiluAndMul is pure, so we can also use a function.
    with use_kernel_mapping(
        {
            "surprise_me": {
                "cuda": FuncRepository(
                    "kernels-test/flattened-build",
                    func_name="silu_and_mul",
                    revision="main",
                )
            }
        }
    ):
        silu_and_mul_with_kernel = kernelize(cls(), device="cuda", mode=Mode.INFERENCE)
    Y_kernel = silu_and_mul_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert silu_and_mul.n_calls == 1
    assert silu_and_mul_with_kernel.n_calls == 0


@pytest.mark.neuron_only
def test_hub_forward_neuron():
    torch.manual_seed(0)

    mapping = {"ReLU": {"neuron": LayerRepository(repo_id="kernels-test/relu-nki", version=1, layer_name="ReLU")}}

    relu = ReLU()
    X = torch.randn((16, 16), device="neuron")
    Y = relu(X)

    with use_kernel_mapping(mapping):
        relu_with_kernel = kernelize(ReLUWithKernel(), device="neuron", mode=Mode.INFERENCE)
    Y_kernel = relu_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert relu.n_calls == 1
    assert relu_with_kernel.n_calls == 0

    # Check that the device type can be determined automatically.
    class SMOL(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.relu = ReLUWithKernel()

        def forward(self, x):
            return self.relu(self.linear(x))

    smol = SMOL().to("neuron")

    Y = smol(X)

    with use_kernel_mapping(mapping):
        smol = kernelize(smol, mode=Mode.INFERENCE)
    Y_kernel = smol(X)

    torch.testing.assert_close(Y, Y_kernel)
    assert smol.relu.n_calls == 1


@pytest.mark.tpu_only
def test_hub_forward_tpu():
    torch.manual_seed(0)

    mapping = {"ReLU": {"tpu": LayerRepository(repo_id="kernels-test/relu-tpu", version=1, layer_name="ReLU")}}

    relu = ReLU()
    X = torch.randn((16, 16), device="tpu")
    Y = relu(X)

    with use_kernel_mapping(mapping):
        relu_with_kernel = kernelize(ReLUWithKernel(), device="tpu", mode=Mode.INFERENCE)
    Y_kernel = relu_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert relu.n_calls == 1
    assert relu_with_kernel.n_calls == 0

    # Check that the device type can be determined automatically.
    class SMOL(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.relu = ReLUWithKernel()

        def forward(self, x):
            return self.relu(self.linear(x))

    smol = SMOL().to("tpu")

    Y = smol(X)

    with use_kernel_mapping(mapping):
        smol = kernelize(smol, mode=Mode.INFERENCE)
    Y_kernel = smol(X)

    torch.testing.assert_close(Y, Y_kernel)
    assert smol.relu.n_calls == 1


@pytest.mark.rocm_only
def test_hub_forward_rocm():
    torch.manual_seed(0)

    silu_and_mul = SiluAndMul()
    X = torch.randn((32, 64))
    Y = silu_and_mul(X)

    silu_and_mul_with_kernel = kernelize(SiluAndMulNoCompileKernel(), device="rocm", mode=Mode.INFERENCE)
    Y_kernel = silu_and_mul_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert silu_and_mul.n_calls == 1
    # Should use kernel (n_calls == 0) if ROCm kernel is available, otherwise fallback (n_calls == 1)
    # The exact behavior depends on whether the test kernel exists for ROCm
    assert silu_and_mul_with_kernel.n_calls in [0, 1]


@pytest.mark.xpu_only
def test_hub_forward_xpu():
    torch.manual_seed(0)

    hidden_size = 1024
    weight = torch.ones(hidden_size, device="xpu")
    rms_norm = RMSNorm(weight).to("xpu")
    X = torch.randn(4, 16, hidden_size, device="xpu", dtype=torch.float32)
    Y = rms_norm(X)

    rms_norm_with_kernel = kernelize(RMSNormWithKernel(weight), mode=Mode.INFERENCE, device="xpu")
    Y_kernel = rms_norm_with_kernel(X)

    torch.testing.assert_close(Y_kernel, Y)

    assert rms_norm.n_calls == 1
    assert rms_norm_with_kernel.n_calls == 0


def test_rocm_kernel_mapping(device):
    """Test that ROCm shorthand device mapping works correctly."""

    # Lookup uses the GPU capability, so it fails for non-ROCm/CUDA.
    if device not in ["cuda", "rocm"]:
        pytest.skip("Test only applicable to CUDA and ROCM devices")

    kernel_layer_mapping = {
        "SiluAndMul": {
            "rocm": LayerRepository(
                repo_id="kernels-test/silu-and-mul",
                layer_name="SiluAndMul",
                revision="main",
            )
        }
    }

    # Test that the mapping is processed correctly
    with use_kernel_mapping(kernel_layer_mapping, inherit_mapping=False):
        mapping = _KERNEL_MAPPING.get()

        # Verify the mapping exists
        assert "SiluAndMul" in mapping
        assert "rocm" in mapping["SiluAndMul"]

        # Verify the repository is correctly stored
        rocm_repos = mapping["SiluAndMul"]["rocm"]
        assert rocm_repos is not None
        assert rocm_repos.repos_for_device()[Mode.FALLBACK]._repo_id == "kernels-test/silu-and-mul"
        assert rocm_repos.repos_for_device()[Mode.FALLBACK].layer_name == "SiluAndMul"


@pytest.mark.cuda_only
def test_capability():
    linear = TorchLinearWithCounter(32, 32).to("cuda")
    with use_kernel_mapping(
        {
            "Linear": {
                Device(
                    type="cuda",
                    properties=CUDAProperties(min_capability=75, max_capability=sys.maxsize),
                ): LayerRepository(
                    repo_id="kernels-test/backward-marker-test",
                    layer_name="LinearBackward",
                    revision="main",
                )
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)

        # Check that we called out to the kernel.
        assert linear.n_calls == 0

    with use_kernel_mapping(
        {
            "Linear": {
                Device(
                    type="cuda",
                    properties=CUDAProperties(min_capability=sys.maxsize, max_capability=sys.maxsize),
                ): LayerRepository(
                    repo_id="kernels-test/backward-marker-test",
                    layer_name="LinearBackward",
                    revision="main",
                )
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)

        # Check that we didn't call out to the kernel because there is
        # is no kernel with a matching capability..
        assert linear.n_calls == 1


def test_layer_fallback_works():
    @use_kernel_forward_from_hub("SiluAndMulNonExisting")
    class SiluAndMulWithKernelFallback(SiluAndMul):
        pass

    # Check that we don't raise an exception for a non-existing kernel.
    silu_and_mul = SiluAndMulWithKernelFallback()
    kernelize(silu_and_mul, device="cuda", mode=Mode.INFERENCE)


def test_missing_kernel_build_falls_back(monkeypatch, caplog):
    repo = LayerRepository(
        repo_id="kernels-test/no-compatible-build",
        layer_name="SiluAndMul",
        version=1,
    )

    def unavailable_build():
        raise FileNotFoundError("Cannot find a build variant for this system")

    monkeypatch.setattr(repo, "load", unavailable_build)
    layer = SiluAndMulWithKernel()
    mapping = {"SiluAndMul": {"cuda": repo}}

    with (
        use_kernel_mapping(mapping, inherit_mapping=False),
        caplog.at_level(logging.INFO, logger="kernels._internals.layer.layer"),
    ):
        kernelize(layer, device="cuda", mode=Mode.INFERENCE, use_fallback=KernelizeFallback.ALL)
    assert "Kernel for layer `SiluAndMul` on cuda could not be loaded" in caplog.text

    with use_kernel_mapping(mapping, inherit_mapping=False):
        with pytest.raises(FileNotFoundError, match="Cannot find a build variant"):
            kernelize(layer, device="cuda", mode=Mode.INFERENCE)
        with pytest.raises(FileNotFoundError, match="Cannot find a build variant"):
            kernelize(layer, device="cuda", mode=Mode.INFERENCE, use_fallback=False)


def _hub_error(status_code: int) -> HfHubHTTPError:
    response = httpx.Response(status_code, request=httpx.Request("GET", "https://huggingface.co"))
    return HfHubHTTPError("Hub error", response=response)


@pytest.mark.parametrize("token", [None, "hf_test_token"])
def test_hub_rate_limit_falls_back(monkeypatch, caplog, token):
    monkeypatch.setattr("kernels._internals.layer.layer.get_token", lambda: token)
    repo = LayerRepository(repo_id="kernels-test/rate-limited", layer_name="SiluAndMul", version=1)
    error = _hub_error(429)

    def rate_limited():
        raise error

    monkeypatch.setattr(repo, "load", rate_limited)
    mapping = {"SiluAndMul": {"cpu": repo}}
    x = torch.randn(4, 16)
    expected = F.silu(x[..., :8]) * x[..., 8:]

    with use_kernel_mapping(mapping, inherit_mapping=False):
        for fallback in [KernelizeFallback.CANNOT_LOAD, KernelizeFallback.ALL]:
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="kernels._internals.layer.layer"):
                model = kernelize(SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=fallback)
            torch.testing.assert_close(model(x), expected)
            assert "rate limit exceeded while loading the kernel for layer `SiluAndMul`" in caplog.text
            assert ("Authenticating raises the rate limit" in caplog.text) == (token is None)

        # Without `CANNOT_LOAD`, the original error is raised.
        for fallback in [KernelizeFallback.DEFAULT, False]:
            with pytest.raises(HfHubHTTPError) as exc_info:
                kernelize(SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=fallback)
            assert exc_info.value is error


@pytest.mark.parametrize("status_code", [401, 403, 500])
def test_other_hub_errors_do_not_fall_back(monkeypatch, status_code):
    repo = LayerRepository(repo_id="kernels-test/hub-error", layer_name="SiluAndMul", version=1)
    error = _hub_error(status_code)

    def failing_load():
        raise error

    monkeypatch.setattr(repo, "load", failing_load)

    with use_kernel_mapping({"SiluAndMul": {"cpu": repo}}, inherit_mapping=False):
        with pytest.raises(HfHubHTTPError) as exc_info:
            kernelize(SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=KernelizeFallback.ALL)
    assert exc_info.value is error


def test_hub_rate_limit_outside_trust_check_falls_back(monkeypatch, tmp_path):
    """A 429 from any Hub request during loading falls back, not only the trust check."""
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    api = Mock(spec=HfApi)
    api.get_organization_overview.return_value = SimpleNamespace(trustedKernelPublisher=True)
    api.list_repo_refs.side_effect = _hub_error(429)
    monkeypatch.setattr("kernels._internals.hf_hub._get_hf_api", lambda: api)

    repo = LayerRepository(repo_id="kernels-test/versions", layer_name="SiluAndMul", version=1)
    x = torch.randn(4, 16)
    expected = F.silu(x[..., :8]) * x[..., 8:]

    with use_kernel_mapping({"SiluAndMul": {"cpu": repo}}, inherit_mapping=False):
        model = kernelize(
            SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=KernelizeFallback.ALL
        )
        torch.testing.assert_close(model(x), expected)
        api.list_repo_refs.assert_called()

        with pytest.raises(HfHubHTTPError):
            kernelize(SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=False)


@pytest.mark.parametrize("cached_versions", [[], [1]])
def test_offline_uncached_version_falls_back(monkeypatch, tmp_path, cached_versions):
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    repo_id = "kernels-test/versions"
    repo = LayerRepository(repo_id=repo_id, layer_name="SiluAndMul", version=2)

    refs_dir = _cached_refs_dir(repo_id)
    refs_dir.mkdir(parents=True)
    for version in cached_versions:
        (refs_dir / f"v{version}").write_text("a" * 40)

    layer = SiluAndMulWithKernel()
    mapping = {"SiluAndMul": {"cpu": repo}}
    x = torch.randn(4, 16)
    expected = F.silu(x[..., :8]) * x[..., 8:]

    with use_kernel_mapping(mapping, inherit_mapping=False):
        for fallback in [KernelizeFallback.CANNOT_LOAD, KernelizeFallback.ALL]:
            model = kernelize(SiluAndMulWithKernel(), device="cpu", mode=Mode.INFERENCE, use_fallback=fallback)
            torch.testing.assert_close(model(x), expected)

        with pytest.raises(FileNotFoundError, match="offline mode"):
            kernelize(layer, device="cpu", mode=Mode.INFERENCE, use_fallback=False)


def test_missing_kernel_build_retries_only_on_next_kernelize(monkeypatch):
    repo = LayerRepository(repo_id="kernels-test/no-compatible-build", layer_name="SiluAndMul", version=1)
    attempts = 0

    def unavailable_build():
        nonlocal attempts
        attempts += 1
        raise FileNotFoundError("Cannot find a build variant for this system")

    monkeypatch.setattr(repo, "load", unavailable_build)
    model = nn.Sequential(SiluAndMulWithKernel(), SiluAndMulWithKernel())
    mapping = {"SiluAndMul": {"cpu": repo}}

    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(model, device="cpu", mode=Mode.INFERENCE, use_fallback=KernelizeFallback.ALL)
        assert attempts == 1

        kernelize(model, device="cpu", mode=Mode.INFERENCE, use_fallback=KernelizeFallback.ALL)
        assert attempts == 2

        with pytest.raises(FileNotFoundError, match="Cannot find a build variant"):
            kernelize(model, device="cpu", mode=Mode.INFERENCE, use_fallback=False)
        assert attempts == 3


def test_kernel_condition_skips_kernelization(caplog):
    @use_kernel_forward_from_hub("SiluAndMulNonExisting", condition=lambda module: False)
    class SiluAndMulConditionSkipped(SiluAndMul):
        pass

    silu_and_mul = SiluAndMulConditionSkipped()

    with caplog.at_level(logging.INFO, logger="kernels._internals.layer.kernelize"):
        kernelize(silu_and_mul, device="cuda", mode=Mode.INFERENCE, use_fallback=False)

    assert (
        "Skipping kernelization for `SiluAndMulConditionSkipped` using `SiluAndMulNonExisting` due to kernel_condition."
        in caplog.text
    )

    # The forward was not replaced...
    assert "forward" not in silu_and_mul.__dict__

    # ... and the original implementation is still used.
    X = torch.randn(32, 64)
    silu_and_mul(X)
    assert silu_and_mul.n_calls == 1


def test_kernel_condition_holds():
    @use_kernel_forward_from_hub("SiluAndMulNonExisting", condition=lambda module: True)
    class SiluAndMulConditionHolds(SiluAndMul):
        pass

    silu_and_mul = SiluAndMulConditionHolds()

    # The condition holds, so kernelization is attempted and fails because
    # there is no kernel mapping for the layer.
    with pytest.raises(ValueError, match="No layer mapping for `SiluAndMulNonExisting`"):
        kernelize(silu_and_mul, device="cuda", mode=Mode.INFERENCE, use_fallback=False)


def test_kernel_condition_receives_module_instance():
    received = []

    @use_kernel_forward_from_hub(
        "SiluAndMulNonExisting",
        condition=lambda module: received.append(module) or False,
    )
    class SiluAndMulConditionArg(SiluAndMul):
        pass

    silu_and_mul = SiluAndMulConditionArg()
    # No mapping, but uses fallback.
    kernelize(silu_and_mul, device="cuda", mode=Mode.INFERENCE)

    assert received == [silu_and_mul]


def test_kernel_condition_per_instance():
    @use_kernel_forward_from_hub("SiluAndMulNonExisting", condition=lambda module: module.allow_kernel)
    class SiluAndMulConditional(SiluAndMul):
        def __init__(self, allow_kernel: bool):
            super().__init__()
            self.allow_kernel = allow_kernel

    skipped = SiluAndMulConditional(allow_kernel=False)
    attempted = SiluAndMulConditional(allow_kernel=True)

    # Only the instance for which the condition holds is kernelized.
    kernelize(skipped, device="cuda", mode=Mode.INFERENCE, use_fallback=False)
    with pytest.raises(ValueError, match="No layer mapping for `SiluAndMulNonExisting`"):
        kernelize(attempted, device="cuda", mode=Mode.INFERENCE, use_fallback=False)


def test_kernel_condition_defaults_to_true():
    # Without an explicit condition, kernelization is never skipped. Accessing
    # the condition through an instance must not bind it as a method.
    silu_and_mul = SiluAndMulWithKernel()
    assert SiluAndMulWithKernel.kernel_condition(silu_and_mul)
    assert silu_and_mul.kernel_condition(silu_and_mul)


def test_local_layer_repo(device):
    # Fetch a kernel to the local cache.
    path = install_kernel("kernels-test/backward-marker-test", revision="main")

    linear = TorchLinearWithCounter(32, 32).to(device)

    with use_kernel_mapping(
        {
            "Linear": {
                device: LocalLayerRepository(
                    # install_kernel will give the fully-resolved path.
                    repo_path=path.parent.parent,
                    layer_name="LinearBackward",
                )
            }
        },
        inherit_mapping=False,
    ):
        kernelize(linear, mode=Mode.INFERENCE)

    X = torch.randn(10, 32, device=device)
    linear(X)
    assert linear.n_calls == 0


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls", [SiluAndMulWithKernel, SiluAndMulNoCompileKernel])
@pytest.mark.parametrize("device", ["cuda"])
def test_torch_compile_layer_without_fallback(cls, device):
    silu_and_mul = SiluAndMul()

    X = torch.randn((32, 64), dtype=torch.float32, device=device)
    Y = silu_and_mul(X)

    silu_and_mul_with_kernel = cls()
    silu_and_mul_with_kernel.eval()

    ctx = (
        pytest.raises(ValueError, match="does not support torch.compile")
        if cls is SiluAndMulNoCompileKernel
        else nullcontext()
    )
    with ctx:
        silu_and_mul_with_kernel = kernelize(
            silu_and_mul_with_kernel,
            device=device,
            mode=Mode.INFERENCE | Mode.TORCH_COMPILE,
            use_fallback=False,
        )
    silu_and_mul_compiled = torch.compile(silu_and_mul_with_kernel, fullgraph=True)

    Y_compiled = silu_and_mul_compiled(X)

    torch.testing.assert_close(Y_compiled, Y)


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls", [SiluAndMulWithKernel, SiluAndMulNoCompileKernel])
@pytest.mark.parametrize("device", ["cuda"])
def test_torch_compile_layer_with_fallback(cls, device):
    silu_and_mul = SiluAndMul()

    X = torch.randn((32, 64), dtype=torch.float32, device=device)
    Y = silu_and_mul(X)

    silu_and_mul_with_kernel = cls()
    silu_and_mul_with_kernel.eval()
    silu_and_mul_with_kernel = kernelize(
        silu_and_mul_with_kernel,
        device=device,
        mode=Mode.INFERENCE | Mode.TORCH_COMPILE,
    )
    silu_and_mul_compiled = torch.compile(silu_and_mul_with_kernel, fullgraph=True)

    Y_compiled = silu_and_mul_compiled(X)

    torch.testing.assert_close(Y_compiled, Y)


@pytest.mark.cuda_only
def test_mapping_contexts():
    # Make sure we start from scratch.
    register_kernel_mapping(kernel_layer_mapping, inherit_mapping=False)

    assert set(_KERNEL_MAPPING.get().keys()) == {
        "SiluAndMul",
        "SiluAndMulStringDevice",
        "SiluAndMulNoCompile",
        "LigerRMSNorm",
    }

    extra_mapping1 = {
        "TestKernel": {
            Device(type="cuda"): LayerRepository(
                repo_id="kernels-test/silu-and-mul",
                layer_name="SiluAndMul",
                revision="layers",
            )
        }
    }

    with use_kernel_mapping(extra_mapping1):
        assert set(_KERNEL_MAPPING.get().keys()) == {
            "SiluAndMul",
            "SiluAndMulStringDevice",
            "SiluAndMulNoCompile",
            "LigerRMSNorm",
            "TestKernel",
        }

        extra_mapping2 = {
            "SiluAndMul": {
                Device(type="cuda"): LayerRepository(
                    repo_id="kernels-community/non-existing",
                    layer_name="SiluAndMul",
                    revision="layers",
                )
            }
        }

        with use_kernel_mapping(extra_mapping2):
            assert set(_KERNEL_MAPPING.get().keys()) == {
                "SiluAndMul",
                "SiluAndMulStringDevice",
                "SiluAndMulNoCompile",
                "LigerRMSNorm",
                "TestKernel",
            }
            assert (
                _KERNEL_MAPPING.get()["SiluAndMul"]["cuda"].repos_for_device()[Mode.FALLBACK]._repo_id
                == "kernels-community/non-existing"
            )

        assert set(_KERNEL_MAPPING.get().keys()) == {
            "SiluAndMul",
            "SiluAndMulStringDevice",
            "SiluAndMulNoCompile",
            "LigerRMSNorm",
            "TestKernel",
        }
        assert (
            _KERNEL_MAPPING.get()["SiluAndMul"]["cuda"].repos_for_device()[Mode.FALLBACK]._repo_id
            == "kernels-test/silu-and-mul"
        )

        with use_kernel_mapping(extra_mapping2, inherit_mapping=False):
            assert set(_KERNEL_MAPPING.get().keys()) == {
                "SiluAndMul",
            }
            assert (
                _KERNEL_MAPPING.get()["SiluAndMul"]["cuda"].repos_for_device()[Mode.FALLBACK]._repo_id
                == "kernels-community/non-existing"
            )

        assert set(_KERNEL_MAPPING.get().keys()) == {
            "SiluAndMul",
            "SiluAndMulStringDevice",
            "SiluAndMulNoCompile",
            "LigerRMSNorm",
            "TestKernel",
        }
        assert (
            _KERNEL_MAPPING.get()["SiluAndMul"]["cuda"].repos_for_device()[Mode.FALLBACK]._repo_id
            == "kernels-test/silu-and-mul"
        )

    assert set(_KERNEL_MAPPING.get().keys()) == {
        "SiluAndMul",
        "SiluAndMulStringDevice",
        "SiluAndMulNoCompile",
        "LigerRMSNorm",
    }


def test_layer_repository_requires_version_or_revision():
    with pytest.raises(ValueError, match="Either a revision or a version must be specified"):
        LayerRepository(repo_id="kernels-test/silu-and-mul", layer_name="SiluAndMul")


@pytest.mark.parametrize("user_agent", [None, "transformers/5.0.0", {"transformers": "5.0.0"}])
def test_layer_repository_forwards_user_agent(monkeypatch, user_agent):
    calls = []

    def get_kernel(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return SimpleNamespace(layers=SimpleNamespace(SiluAndMul=SiluAndMul))

    monkeypatch.setattr("kernels._internals.layer.layer.get_kernel", get_kernel)
    repo = LayerRepository(
        repo_id="kernels-test/silu-and-mul",
        layer_name="SiluAndMul",
        revision="main",
        user_agent=user_agent,
    )

    assert repo.load() is SiluAndMul
    assert calls == [
        (
            "kernels-test/silu-and-mul",
            {
                "revision": "main",
                "version": None,
                "trust_remote_code": False,
                "user_agent": user_agent,
                "check_arch": True,
            },
        )
    ]


def test_layer_repository_with_trust_remote_code_allowlist_is_hashable():
    allowlist = ["untrusted-org/allowed-kernel"]
    repo = LayerRepository(
        repo_id="untrusted-org/allowed-kernel",
        layer_name="SiluAndMul",
        revision="main",
        trust_remote_code=allowlist,
    )

    original_hash = hash(repo)
    allowlist.append("untrusted-org/another-kernel")

    assert hash(repo) == original_hash


def test_layer_repository_trust_remote_code_allowlist_blocks_unlisted():
    repo = LayerRepository(
        repo_id="kernels-test-untrusted/not-a-trused-org-kernel",
        layer_name="SiluAndMul",
        revision="main",
        trust_remote_code=["kernels-test-untrusted/ci-test-kernel"],
    )

    with pytest.raises(ValueError, match=r"not from a trusted publisher"):
        repo.load()


def test_validate_kernel_layer():
    class BadLayer(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.foo = 42

    def stub_repo(layer):
        return LayerRepository(
            repo_id="kernels-test/nonexisting",
            layer_name=layer.__name__,
            revision="main",
        )

    with pytest.raises(
        TypeError,
        match="`kernels-test/nonexisting`.*layer `BadLayer` must not override",
    ):
        _validate_layer(cls=BadLayer, check_cls=SiluAndMul, repo=stub_repo(BadLayer))

    class BadLayer2(nn.Module):
        foo: int = 42

    with pytest.raises(
        TypeError,
        match="`kernels-test/nonexisting`.*layer `BadLayer2` must not contain.*SiluAndMul",
    ):
        _validate_layer(cls=BadLayer2, check_cls=SiluAndMul, repo=stub_repo(BadLayer2))

    class BadLayer3(nn.Module):
        def forward(self, x: torch.Tensor, foo: int) -> torch.Tensor: ...

    with pytest.raises(
        TypeError,
        match="Forward.*`kernels-test/nonexisting`.*layer `BadLayer3` does not match `SiluAndMul`: different number of arguments",
    ):
        _validate_layer(cls=BadLayer3, check_cls=SiluAndMul, repo=stub_repo(BadLayer3))

    class BadLayer4(nn.Module):
        def forward(self, *, x: torch.Tensor) -> torch.Tensor: ...

    with pytest.raises(
        TypeError,
        match="Forward.*`kernels-test/nonexisting`.*layer `BadLayer4` does not match `SiluAndMul`: different kind of arguments",
    ):
        _validate_layer(cls=BadLayer4, check_cls=SiluAndMul, repo=stub_repo(BadLayer4))


@pytest.mark.cuda_only
def test_invalid_mode_for_mapping_rejected():
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearNoBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        with pytest.raises(ValueError, match="does not support backward"):
            kernelize(linear, mode=Mode.TRAINING, use_fallback=KernelizeFallback.NONE)

        # With fallback, the original forward is kept
        kernelize(linear, mode=Mode.TRAINING)

    linear(torch.randn(10, 32, device="cuda"))
    assert linear.n_calls == 1


@pytest.mark.cuda_only
def test_kernel_modes():
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    # Case 1: layer without further specification, becomes the
    #         base layer.
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": LayerRepository(
                    repo_id="kernels-test/backward-marker-test",
                    layer_name="LinearBackward",
                    revision="main",
                )
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        assert linear.n_calls == 0

    # Case 2: register a kernel just for training. If no base kernel
    #         layer is registered, we fall back to the original layer.
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # Training has a kernel, so fallback.
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # TRAINING | TORCH_COMPILE cannot fall back to TRAINING kernel, so uses original.
        assert linear.n_calls == 1

    # Case 3: register a kernel just for training and one for fallback.
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.FALLBACK: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # Falls back to TRAINING.
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # Falls back to the TRAINING kernel.
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # TRAINING | TORCH_COMPILE falls back to FALLBACK kernel.
        assert linear.n_calls == 1

    # Case 4: register a kernel with two preferences.
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.TRAINING | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # Falls back to the TRAINING | TORCH_COMPILE kernel.
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # TRAINING can fall back to TRAINING | TORCH_COMPILE kernel.
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # Uses TRAINING | TORCH_COMPILE kernel.
        assert linear.n_calls == 1


@pytest.mark.cuda_only
def test_fallback_used_when_training():
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    # Case 1: kernel with explicit backward support should always
    #         use the kernel.
    with use_kernel_mapping(
        {
            "Linear": {
                Device(type="cuda"): LayerRepository(
                    repo_id="kernels-test/backward-marker-test",
                    layer_name="LinearBackward",
                    revision="main",
                )
            }
        }
    ):
        linear.train()
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        linear.eval()
        linear(X)
        assert linear.n_calls == 0

    # Case 2: kernel with implicit backward support should always
    #         use the kernel.
    with use_kernel_mapping(
        {
            "Linear": {
                Device(type="cuda"): LayerRepository(
                    repo_id="kernels-test/backward-marker-test",
                    layer_name="LinearImplicitBackward",
                    revision="main",
                )
            }
        }
    ):
        linear.train()
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        linear.eval()
        linear(X)
        assert linear.n_calls == 0


def test_invalid_mode_rejected():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _ = Mode.INFERENCE | Mode.TRAINING

    with pytest.raises(ValueError, match="cannot be combined with other modes"):
        _ = Mode.FALLBACK | Mode.TORCH_COMPILE

    with pytest.raises(ValueError, match="can only be used to register kernel mappings"):
        kernelize(torch.nn.Linear(32, 32), mode=Mode.FALLBACK)

    with pytest.raises(ValueError, match="mode must contain"):
        kernelize(torch.nn.Linear(32, 32), mode=Mode.TORCH_COMPILE)


@pytest.mark.cuda_only
def test_kernel_modes_inference():
    """Test inference-specific fallback scenarios."""
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    # Case 1: register a kernel just for inference
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        linear(X)
        # INFERENCE | TORCH_COMPILE cannot fall back to INFERENCE kernel, so uses original
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # No training kernel, so fallback to original
        assert linear.n_calls == 2

    # Case 2: register a kernel just for inference + torch.compile
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 2

        kernelize(linear, mode=Mode.INFERENCE)
        linear(X)
        # INFERENCE falls back to INFERENCE | TORCH_COMPILE kernel
        assert linear.n_calls == 2

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # No training kernel, so fallback to original
        assert linear.n_calls == 3

    # Case 3: register both inference kernels
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.INFERENCE | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # Uses exact INFERENCE kernel
        assert linear.n_calls == 3

        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        linear(X)
        # Uses exact INFERENCE | TORCH_COMPILE kernel
        assert linear.n_calls == 3

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # No training kernel, so fallback to original
        assert linear.n_calls == 4


@pytest.mark.cuda_only
def test_kernel_modes_mixed():
    """Test mixed training and inference kernel scenarios."""
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    # Case 1: register both base inference and training kernels
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        linear(X)
        # INFERENCE | TORCH_COMPILE cannot fall back to INFERENCE kernel, so uses original
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # TRAINING | TORCH_COMPILE cannot fall back to TRAINING kernel, so uses original
        assert linear.n_calls == 2

    # Case 2: register all four kernel modes
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.INFERENCE | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.TRAINING | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # Uses exact INFERENCE kernel
        assert linear.n_calls == 2

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # Uses exact TRAINING kernel
        assert linear.n_calls == 2

        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        linear(X)
        # Uses exact INFERENCE | TORCH_COMPILE kernel
        assert linear.n_calls == 2

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # Uses exact TRAINING | TORCH_COMPILE kernel
        assert linear.n_calls == 2


@pytest.mark.cuda_only
def test_kernel_modes_cross_fallback():
    """Test cross-mode fallback scenarios from inference to training modes."""
    linear = TorchLinearWithCounter(32, 32).to("cuda")

    # Case 1: Only training kernel registered - inference should fall back to training
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.TRAINING: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # INFERENCE falls back to TRAINING kernel
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # TRAINING uses the kernel directly
        assert linear.n_calls == 0

    # Case 2: Only training + torch.compile kernel registered
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.TRAINING | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    )
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.INFERENCE)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # INFERENCE falls back to TRAINING | TORCH_COMPILE kernel
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.INFERENCE | Mode.TORCH_COMPILE)
        linear(X)
        # INFERENCE | TORCH_COMPILE falls back to TRAINING | TORCH_COMPILE kernel
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING)
        linear(X)
        # TRAINING falls back to TRAINING | TORCH_COMPILE kernel
        assert linear.n_calls == 0

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # TRAINING | TORCH_COMPILE uses the kernel directly
        assert linear.n_calls == 0

    # Case 3: Test that training modes don't fall back to inference modes
    with use_kernel_mapping(
        {
            "Linear": {
                "cuda": {
                    Mode.INFERENCE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                    Mode.INFERENCE | Mode.TORCH_COMPILE: LayerRepository(
                        repo_id="kernels-test/backward-marker-test",
                        layer_name="LinearBackward",
                        revision="main",
                    ),
                }
            }
        }
    ):
        kernelize(linear, mode=Mode.TRAINING)
        X = torch.randn(10, 32, device="cuda")
        linear(X)
        # TRAINING should NOT fall back to inference kernels, use original
        assert linear.n_calls == 1

        kernelize(linear, mode=Mode.TRAINING | Mode.TORCH_COMPILE)
        linear(X)
        # TRAINING | TORCH_COMPILE should NOT fall back to inference kernels, use original
        assert linear.n_calls == 2


def test_layer_versions(device):
    @use_kernel_forward_from_hub("Version")
    class Version(nn.Module):
        def forward(self) -> int:
            return 0

    version = Version()

    with use_kernel_mapping(
        {
            "Version": {
                Device(type=device): LayerRepository(
                    repo_id="kernels-test/versions",
                    layer_name="Version",
                    revision="main",
                )
            }
        }
    ):
        version = kernelize(version, device=device, mode=Mode.INFERENCE)
        assert version() == 2

    with use_kernel_mapping(
        {
            "Version": {
                Device(type=device): LayerRepository(
                    repo_id="kernels-test/versions",
                    layer_name="Version",
                    version=1,
                )
            }
        }
    ):
        version = kernelize(version, device=device, mode=Mode.INFERENCE)
        assert version() == 1

    with use_kernel_mapping(
        {
            "Version": {
                Device(type=device): LayerRepository(
                    repo_id="kernels-test/versions",
                    layer_name="Version",
                    version=2,
                )
            }
        }
    ):
        version = kernelize(version, device=device, mode=Mode.INFERENCE)
        assert version() == 2

    with use_kernel_mapping(
        {
            "Version": {
                Device(type=device): LayerRepository(
                    repo_id="kernels-test/versions",
                    layer_name="Version",
                    version=0,
                )
            }
        }
    ):
        with pytest.raises(ValueError, match=r"Version 0 not found, available versions: 1, 2.*"):
            kernelize(version, device=device, mode=Mode.INFERENCE)

    with pytest.raises(ValueError, match=r"Either a revision or a version.*not both"):
        use_kernel_mapping(
            {
                "Version": {
                    Device(type=device): LayerRepository(
                        repo_id="kernels-test/versions",
                        layer_name="Version",
                        revision="v0.1.0",
                        version=1,
                    )
                }
            }
        )


@pytest.mark.cuda_only
def test_local_overrides_layer(monkeypatch, local_kernel_path):
    # The primary validation is in the get_kernel tests. Here we just want
    # to ensure that the lookups also happen in layers.

    mapping = {
        "SiluAndMul": {
            Device(type="cuda"): LayerRepository(
                repo_id="kernels-test/silu-and-mul",
                layer_name="SiluAndMul",
                revision="main",
            ),
        },
    }

    model = SiluAndMulWithKernel()

    with use_kernel_mapping(mapping, inherit_mapping=False):
        with pytest.raises(HfHubHTTPError):
            kernelize(model, device="cuda", mode=Mode.INFERENCE)

    with monkeypatch.context() as m:
        m.setenv(
            "LOCAL_KERNELS",
            f"kernels-test/silu-and-mul={str(local_kernel_path)}:kernels-test/non-existing2=/non/existing",
        )
        kernelize(model, device="cuda", mode=Mode.INFERENCE)


class _KernelizedStub(nn.Module):
    can_torch_compile = True
    has_backward = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input + 1


@use_kernel_forward_from_hub("StubLayer")
class StubLayer(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input


@use_kernel_forward_from_hub("StubFunc")
def stub_func(input: torch.Tensor) -> torch.Tensor:
    return input


@use_kernelized_func(stub_func)
class ModelUsingStubFunc(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return stub_func(input)


@pytest.fixture
def stub_kernel(monkeypatch):
    """Replace kernel loading by a stub layer, so that the tests run offline."""

    def _get_layer_memoize(repo, module_class):
        return _KernelizedStub

    monkeypatch.setattr("kernels._internals.layer.layer._get_layer_memoize", _get_layer_memoize)


def _stub_repo(layer_name: str) -> LayerRepository:
    return LayerRepository(repo_id="kernels-test/stub", layer_name=layer_name, version=1)


def test_get_kernelized_layers(stub_kernel):
    model = nn.Sequential(nn.Linear(4, 4), StubLayer(), nn.Sequential(StubLayer()))
    repo = _stub_repo("StubLayer")

    with use_kernel_mapping({"StubLayer": {"cpu": repo}}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")

    assert get_kernelized_layers(model) == KernelizedLayers(
        layers={"1": KernelizedLayer(model[1], repo), "2.0": KernelizedLayer(model[2][0], repo)}
    )


def test_kernelize_does_not_configure_root_logging(stub_kernel, monkeypatch):
    mapping = {"StubLayer": {"cpu": _stub_repo("StubLayer")}}
    root_logger = logging.getLogger()

    with monkeypatch.context() as patch, use_kernel_mapping(mapping, inherit_mapping=False):
        patch.setattr(root_logger, "handlers", [])
        kernelize(StubLayer(), mode=Mode.INFERENCE, device="cpu")
        assert not root_logger.handlers


def test_get_kernelized_layers_fallback(stub_kernel):
    model = nn.Sequential(StubLayer())

    # No mapping for the CPU, so the layer falls back to its original forward.
    with use_kernel_mapping({"StubLayer": {"cuda": _stub_repo("StubLayer")}}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")

    assert get_kernelized_layers(model) == KernelizedLayers()


def test_get_kernelized_layers_cleared_on_rekernelize(stub_kernel):
    repo = _stub_repo("StubLayer")
    model = nn.Sequential(StubLayer())

    with use_kernel_mapping({"StubLayer": {"cpu": repo}}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")
    assert get_kernelized_layers(model) == KernelizedLayers(layers={"0": KernelizedLayer(model[0], repo)})

    with use_kernel_mapping({}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")
    assert get_kernelized_layers(model) == KernelizedLayers()


def test_get_kernelized_layers_func(stub_kernel):
    repo = _stub_repo("StubFunc")
    model = nn.Sequential(ModelUsingStubFunc())

    with use_kernel_mapping({"StubFunc": {"cpu": repo}}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")

    assert get_kernelized_layers(model) == KernelizedLayers(
        funcs={("0", "StubFunc"): KernelizedFunc(model[0]._kernel_funcs["StubFunc"], repo)}
    )


@pytest.fixture
def heterogeneous_gpus(monkeypatch):
    """Pretend that we are on CUDA, device 0 has capability 7.5, device 1 has 9.0, and the current device is 0."""
    state = {"current": 0}
    capabilities = {0: (7, 5), 1: (9, 0)}

    def get_device_capability(device=None):
        return capabilities[state["current"] if device is None else device]

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)
    return state


def _capability_mapping(repo_sm75: LayerRepository, repo_sm90: LayerRepository):
    return {
        "StubLayer": {
            Device(type="cuda", properties=CUDAProperties(min_capability=70, max_capability=79)): repo_sm75,
            Device(type="cuda", properties=CUDAProperties(min_capability=90, max_capability=99)): repo_sm90,
        }
    }


def test_capability_is_not_cached(heterogeneous_gpus):
    repo_sm75 = LayerRepository(repo_id="kernels-test/sm75", layer_name="StubLayer", version=1)
    repo_sm90 = LayerRepository(repo_id="kernels-test/sm90", layer_name="StubLayer", version=1)

    with use_kernel_mapping(_capability_mapping(repo_sm75, repo_sm90), inherit_mapping=False):
        cuda_repos = _KERNEL_MAPPING.get()["StubLayer"]["cuda"]

        assert cuda_repos.repos_for_device()[Mode.FALLBACK] == repo_sm75
        heterogeneous_gpus["current"] = 1
        assert cuda_repos.repos_for_device()[Mode.FALLBACK] == repo_sm90

        # An explicit device index takes precedence over the current device.
        assert cuda_repos.repos_for_device(0)[Mode.FALLBACK] == repo_sm75
        assert cuda_repos.repos_for_device(1)[Mode.FALLBACK] == repo_sm90


def test_kernelize_device_index(stub_kernel, heterogeneous_gpus):
    repo_sm75 = LayerRepository(repo_id="kernels-test/sm75", layer_name="StubLayer", version=1)
    repo_sm90 = LayerRepository(repo_id="kernels-test/sm90", layer_name="StubLayer", version=1)
    mapping = _capability_mapping(repo_sm75, repo_sm90)

    # Without an index, the current device is used.
    for current, expected in ((0, repo_sm75), (1, repo_sm90)):
        heterogeneous_gpus["current"] = current
        model = nn.Sequential(StubLayer())
        with use_kernel_mapping(mapping, inherit_mapping=False):
            kernelize(model, mode=Mode.INFERENCE, device="cuda")
        assert model[0]._kernel_repo == expected

    # An explicit index takes precedence over the current device.
    heterogeneous_gpus["current"] = 0
    for index, expected in ((0, repo_sm75), (1, repo_sm90)):
        model = nn.Sequential(StubLayer())
        with use_kernel_mapping(mapping, inherit_mapping=False):
            kernelize(model, mode=Mode.INFERENCE, device=torch.device("cuda", index))
        assert model[0]._kernel_repo == expected


@pytest.mark.parametrize("is_rocm", [False, True])
def test_kernelize_torch_device_rocm(stub_kernel, monkeypatch, is_rocm):
    monkeypatch.setattr(torch.version, "hip", "7.0" if is_rocm else None)
    monkeypatch.setattr(torch.version, "cuda", None if is_rocm else "12.8")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 4))

    repo_cuda = LayerRepository(repo_id="kernels-test/cuda", layer_name="StubLayer", version=1)
    repo_rocm = LayerRepository(repo_id="kernels-test/rocm", layer_name="StubLayer", version=1)
    mapping = {"StubLayer": {"cuda": repo_cuda, "rocm": repo_rocm}}

    # ROCm devices use the `cuda` device type in Torch.
    model = nn.Sequential(StubLayer())
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(model, mode=Mode.INFERENCE, device=torch.device("cuda", 0))
    assert model[0]._kernel_repo == (repo_rocm if is_rocm else repo_cuda)


@pytest.fixture(
    params=[
        LayerRepository,
        FuncRepository,
        LocalLayerRepository,
        LocalFuncRepository,
        LockedLayerRepository,
        LockedFuncRepository,
    ]
)
def repository_factory(request, tmp_path):
    repository = request.param
    kwargs = (
        {"layer_name": "Version"}
        if repository in (LayerRepository, LocalLayerRepository, LockedLayerRepository)
        else {"func_name": "version"}
    )
    if repository in (LocalLayerRepository, LocalFuncRepository):
        return partial(repository, tmp_path, **kwargs)
    if repository in (LockedLayerRepository, LockedFuncRepository):
        kwargs["lockfile"] = Path(__file__).parent / "layer_locking" / "kernels.lock"
    else:
        kwargs["version"] = 2
    return partial(repository, "kernels-test/versions", **kwargs)


@pytest.mark.parametrize("check_arch", [True, False])
def test_repositories_are_picklable(repository_factory, check_arch):
    repo = repository_factory(check_arch=check_arch)

    for restore in (copy.deepcopy, lambda repo: pickle.loads(pickle.dumps(repo))):
        restored = restore(repo)
        assert restored == repo
        assert hash(restored) == hash(repo)
        assert str(restored) == str(repo)


def test_repository_arch_check_affects_equality(repository_factory):
    default = repository_factory()
    checked = repository_factory(check_arch=True)
    unchecked = repository_factory(check_arch=False)

    assert default == checked
    assert hash(default) == hash(checked)
    assert checked != unchecked
    assert len({default, checked, unchecked}) == 2


def test_locked_repository_restores_rust_objects(tmp_path):
    target = KernelDependency("kernels-test/target", KernelVersion.Version(3))
    other_version = KernelDependency("kernels-test/other", KernelVersion.Version(1))
    other_revision = KernelDependency("kernels-test/revision", KernelVersion.Revision("main"))
    locks = KernelLocks(
        {
            other_version: KernelLock("a" * 40),
            target: KernelLock("b" * 40),
            other_revision: KernelLock("c" * 40),
        }
    )
    lockfile = tmp_path / "kernels.lock"
    lockfile.write_text(locks.to_json())

    repo = LockedLayerRepository("kernels-test/target", layer_name="Layer", lockfile=lockfile)
    restored = pickle.loads(pickle.dumps(repo))

    assert restored.kernel_dep == target
    assert restored.kernel_locks == locks
    assert restored.kernel_locks[target] == KernelLock("b" * 40)


def test_get_kernelized_layers_locked_repo_serialization(stub_kernel):
    repo = LockedLayerRepository(
        "kernels-test/versions",
        layer_name="Version",
        lockfile=Path(__file__).parent / "layer_locking" / "kernels.lock",
    )
    model = nn.Sequential(StubLayer())

    with use_kernel_mapping({"StubLayer": {"cpu": repo}}, inherit_mapping=False):
        model = kernelize(model, mode=Mode.INFERENCE, device="cpu")

    for restore in (copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))):
        restored = restore(model)
        assert get_kernelized_layers(restored) == KernelizedLayers(layers={"0": KernelizedLayer(restored[0], repo)})

    # The restored model must still report the original repository type.
    assert isinstance(get_kernelized_layers(pickle.loads(pickle.dumps(model))).layers["0"].repo, LockedLayerRepository)


@pytest.mark.cuda_only
def test_get_kernelized_layers_hub():
    model = kernelize(SiluAndMulWithKernel(), device="cuda", mode=Mode.INFERENCE)

    assert get_kernelized_layers(model) == KernelizedLayers(
        layers={"": KernelizedLayer(model, kernel_layer_mapping["SiluAndMul"][Device(type="cuda")])},
    )
