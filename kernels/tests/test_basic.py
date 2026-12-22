import logging
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import constants
from huggingface_hub.errors import HfHubHTTPError

from kernels import get_kernel, get_local_kernel, has_kernel, install_kernel
from kernels._internals._versions import _cached_refs_dir, resolve_kernel_version, resolve_version_spec_as_ref
from kernels._rust import KernelVersion


@pytest.fixture
def kernel():
    return get_kernel("kernels-community/relu", version=1)


@pytest.fixture
def local_kernel_path():
    # install_kernel works with resolved revisions, so explicitly use v1 here.
    return install_kernel("kernels-community/relu", revision="v1")


@pytest.fixture
def local_kernel(local_kernel_path):
    path = local_kernel_path
    return get_local_kernel(path.parent.parent)


@pytest.fixture
def metal_kernel():
    return get_kernel("kernels-test/relu-metal", version=1)


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("No CUDA")
    return "cuda"


@pytest.mark.cuda_only
def test_relu(kernel, device):
    x = torch.arange(-4, 5, dtype=torch.float32, device=device).view(3, 3)
    y = kernel.relu(x)
    torch.testing.assert_close(y, F.relu(x))


@pytest.mark.cuda_only
def test_local_kernel(local_kernel, device):
    x = torch.arange(-4, 5, dtype=torch.float32, device=device).view(3, 3)
    y = local_kernel.relu(x)
    torch.testing.assert_close(y, F.relu(x))


@pytest.mark.parametrize(
    "repo_revision",
    [
        ("kernels-test/flattened-build", "pre-flattening"),
        ("kernels-test/flattened-build", "main"),
        ("kernels-test/flattened-build", "without-compat-module"),
    ],
)
def test_local_kernel_path_types(repo_revision, device):
    repo_id, revision = repo_revision
    path = install_kernel(repo_id, revision=revision)

    # Top-level repo path
    # ie: /home/ubuntu/.cache/huggingface/hub/models--kernels-community--activation/snapshots/2fafa6a3a38ccb57a1a98419047cf7816ecbc071
    kernel = get_local_kernel(path.parent.parent)
    x = torch.arange(0, 32, dtype=torch.float16, device=device).view(2, 16)
    torch.testing.assert_close(kernel.silu_and_mul(x), silu_and_mul_torch(x))

    # Build directory path
    # ie: /home/ubuntu/.cache/huggingface/hub/models--kernels-community--activation/snapshots/2fafa6a3a38ccb57a1a98419047cf7816ecbc071/build
    kernel = get_local_kernel(path.parent.parent / "build")
    torch.testing.assert_close(kernel.silu_and_mul(x), silu_and_mul_torch(x))

    # Explicit package path
    # ie: /home/ubuntu/.cache/huggingface/hub/models--kernels-community--activation/snapshots/2fafa6a3a38ccb57a1a98419047cf7816ecbc071/build/torch28-cxx11-cu128-x86_64-linux
    kernel = get_local_kernel(path)
    torch.testing.assert_close(kernel.silu_and_mul(x), silu_and_mul_torch(x))


@pytest.mark.darwin_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_relu_metal(metal_kernel, dtype):
    x = torch.arange(-10, 10, dtype=dtype, device="mps")
    y = metal_kernel.relu(x)
    assert torch.allclose(y, torch.relu(x))


@pytest.mark.cuda_only
@pytest.mark.parametrize(
    "kernel_exists",
    [
        ("kernels-community/relu", "main", True),
        ("kernels-test/silu-and-mul", "v1", True),
        # Repo only contains Torch 2.4 kernels (and we don't
        # support/test against this version).
        ("kernels-test/only-torch-2.4", "main", False),
        ("kernels-test/flattened-build", "main", True),
        ("kernels-test/flattened-build", "without-compat-module", True),
    ],
)
def test_has_kernel(kernel_exists):
    repo_id, revision, kernel = kernel_exists
    assert has_kernel(repo_id, revision=revision) == kernel


def test_version():
    kernel = get_kernel("kernels-test/versions", version=1)
    assert kernel.version() == 1
    kernel = get_kernel("kernels-test/versions", version=2)
    assert kernel.version() == 2

    # Numerical ordering, so 2 should come before 10.
    with pytest.raises(ValueError, match="Version 0 not found, available versions: 1, 2, 10.*"):
        kernel = get_kernel("kernels-test/versions", version=0)


def test_version_outdated_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="kernels._internals._versions"):
        kernel = get_kernel("kernels-test/versions", version=1)
    assert kernel.version() == 1
    assert "You are using version 1 of 'kernels-test/versions', but version 10 is available." in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kernels._internals._versions"):
        kernel = get_kernel("kernels-test/versions", version=10)
    assert kernel.version() == 10
    assert "but version" not in caplog.text


def test_no_version_or_revision_error():
    with pytest.raises(ValueError, match="A kernel version or revision must be specified"):
        get_kernel("kernels-test/versions")
    with pytest.raises(ValueError, match="A kernel version or revision must be specified"):
        has_kernel("kernels-test/versions")


def test_noarch_kernel(device):
    supported_devices = ["cpu", "cuda", "xpu"]
    if device not in supported_devices:
        pytest.skip(f"Device is not one of: {','.join(supported_devices)}")
    get_kernel("kernels-test/silu-and-mul", version=1)


def test_get_kernel_with_backend(device):
    x = torch.randn((16, 16), device=device)
    assert has_kernel("kernels-community/relu", version=1)
    relu = get_kernel("kernels-community/relu", version=1)
    torch.testing.assert_close(relu.relu(x), F.relu(x))

    assert has_kernel("kernels-community/relu", version=1, backend=device)
    relu = get_kernel("kernels-community/relu", version=1, backend=device)
    torch.testing.assert_close(relu.relu(x), F.relu(x))

    with pytest.raises(ValueError, match="Invalid backend 'xpu'"):
        get_kernel("kernels-community/relu", version=1, backend="xpu")

    assert has_kernel("kernels-community/relu", version=1, backend="cpu")
    relu = get_kernel("kernels-community/relu", version=1, backend="cpu")
    x = x.cpu()
    torch.testing.assert_close(relu.relu(x), F.relu(x))


@pytest.mark.parametrize(
    "repo_revision",
    [
        ("kernels-test/flattened-build", "pre-flattening"),
        ("kernels-test/flattened-build", "main"),
        ("kernels-test/flattened-build", "without-compat-module"),
    ],
)
def test_flattened_build(repo_revision, device):
    repo_id, revision = repo_revision
    kernel = get_kernel(repo_id, revision=revision)

    x = torch.arange(0, 32, dtype=torch.float16, device=device).view(2, 16)
    torch.testing.assert_close(kernel.silu_and_mul(x), silu_and_mul_torch(x))


def test_local_overrides(monkeypatch, local_kernel_path):
    kernel_path = local_kernel_path

    # Ensure that we are testing with a non-existing kernel, so that we know
    # that the kernel must be local.
    with pytest.raises(HfHubHTTPError):
        get_kernel("kernels-test/activation", revision="main")

    with monkeypatch.context() as m:
        m.setenv(
            "LOCAL_KERNELS",
            f"kernels-test/activation={str(kernel_path)}:kernels-test/non-existing2=/non/existing",
        )
        get_kernel("kernels-test/activation", revision="main")

    with monkeypatch.context() as m:
        m.setenv(
            "LOCAL_KERNELS",
            f"kernels-test/non-existing2=/non/existing:kernels-test/activation={str(kernel_path)}",
        )
        get_kernel("kernels-test/activation", revision="main")

    with monkeypatch.context() as m:
        # Using a non-existing path should error.
        m.setenv(
            "LOCAL_KERNELS",
            "kernels-test/non-existing2=/non/existing:kernels-test/activation=/non/existing",
        )
        with pytest.raises(
            FileNotFoundError,
            match=r"Cannot find a build variant for this system in /non/existing",
        ):
            get_kernel("kernels-test/activation", revision="main")

    with monkeypatch.context() as m:
        # Malformed entries must be rejected.
        m.setenv(
            "LOCAL_KERNELS",
            "kernels-test/non-existing2=/non/existing:kernels-test/activation",
        )
        with pytest.raises(ValueError, match=r"Invalid LOCAL_KERNELS entry"):
            get_kernel("kernels-test/activation", revision="main")


@pytest.mark.neuron_only
def test_neuron():
    relu = get_kernel("kernels-test/relu-nki", version=1)
    x = torch.randn((16, 16), dtype=torch.float16).to(device="neuron")
    torch.testing.assert_close(relu.relu(x), x.relu())


@pytest.mark.tpu_only
def test_tpu():
    relu = get_kernel("kernels-test/relu-tpu", version=1)
    x = torch.randn((16, 16), device="tpu")
    torch.testing.assert_close(relu.relu(x), x.relu())


def test_trust_remote_code_blocks_untrusted_org():
    """Kernels from untrusted orgs should be rejected by default."""
    with pytest.raises(ValueError, match=r"not from a trusted publisher"):
        get_kernel("kernels-test-untrusted/not-a-trused-org-kernel", version=1)


def test_trust_remote_code_allows_trusted_org():
    """Kernels from trusted orgs should not raise a trust error."""
    get_kernel("kernels-community/relu", version=1)


def test_trust_remote_code_flag_allows_untrusted():
    """trust_remote_code=True should bypass the org check."""
    get_kernel("kernels-test-untrusted/ci-test-kernel", version=1, trust_remote_code=True)


def test_trust_remote_code_allowlist_allows_untrusted():
    """An allowlist should bypass the org check for repositories it contains."""
    repo_id = "kernels-test-untrusted/ci-test-kernel"
    get_kernel(repo_id, version=1, trust_remote_code=[repo_id])


def test_trust_remote_code_allowlist_blocks_unlisted():
    """A non-empty allowlist should not bypass the org check for other repositories."""
    with pytest.raises(ValueError, match=r"not from a trusted publisher"):
        get_kernel(
            "kernels-test-untrusted/not-a-trused-org-kernel",
            version=1,
            trust_remote_code=["kernels-test-untrusted/ci-test-kernel"],
        )


def test_install_kernel_offline_with_revision(local_kernel_path):
    """install_kernel should resolve a cached snapshot when HF_HUB_OFFLINE=1."""
    expected_path = local_kernel_path

    path = install_kernel("kernels-community/relu", revision="v1", local_files_only=True)
    assert path == expected_path


def test_install_kernel_offline_avoids_network(monkeypatch, local_kernel_path):
    """When offline, install_kernel must not make any Hub requests."""
    expected_path = local_kernel_path

    class _NoNetwork(RuntimeError):
        pass

    def _fail(*_args, **_kwargs):
        raise _NoNetwork("Hub access attempted in offline test")

    monkeypatch.setattr("huggingface_hub.hf_api.get_session", _fail)

    # Online path must touch the Hub via get_session and therefore fail.
    with pytest.raises(ValueError, match=r"could not verify publisher trust status"):
        install_kernel("kernels-community/relu", revision="v1")

    # Offline mode resolves entirely from the local cache, so get_session is
    # never called.
    path = install_kernel("kernels-community/relu", revision="v1", local_files_only=True)
    assert path == expected_path


def test_install_kernel_offline_with_version(monkeypatch, local_kernel_path):
    """get_kernel(version=) should resolve via local refs when HF_HUB_OFFLINE=1."""
    expected_path = local_kernel_path
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    path = Path(get_kernel("kernels-community/relu", version=1).__file__).parent
    assert path == expected_path


def test_install_kernel_offline_uncached_revision():
    """install_kernel should fail with a helpful error when offline and uncached."""
    with pytest.raises(FileNotFoundError, match=r"local snapshot"):
        install_kernel(
            "kernels-test/this-repo-should-not-exist",
            revision="0000000000000000000000000000000000000000",
            local_files_only=True,
        )


def test_version_resolution_offline_missing():
    """resolve_version_spec_as_ref should raise a clear error when offline and no cache."""
    with pytest.raises(FileNotFoundError, match=r"offline mode"):
        resolve_version_spec_as_ref("kernels-test/this-repo-should-not-exist", 1, local_files_only=True)


def _write_cached_ref(repo_id: str, ref: str, commit: str) -> None:
    refs_dir = _cached_refs_dir(repo_id)
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / ref).write_text(commit)


def test_version_resolution_offline_other_version_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path))
    _write_cached_ref("kernels-test/versions", "v1", "a" * 40)

    with pytest.raises(FileNotFoundError, match=r"cached versions: 1\).*offline mode"):
        resolve_version_spec_as_ref("kernels-test/versions", 2, local_files_only=True)


def test_revision_resolution_offline_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path))

    with pytest.raises(FileNotFoundError, match=r"not in the local cache"):
        resolve_kernel_version("kernels-test/versions", KernelVersion.Revision("main"), local_files_only=True)


def test_version_resolution_offline_malformed_commit(monkeypatch, tmp_path):
    """A malformed ref in the cache is corruption, not a cache miss."""
    monkeypatch.setenv("KERNELS_CACHE", str(tmp_path))
    _write_cached_ref("kernels-test/versions", "v1", "not-a-commit")

    with pytest.raises(ValueError) as exc_info:
        resolve_kernel_version("kernels-test/versions", KernelVersion.Version(1), local_files_only=True)
    assert not isinstance(exc_info.value, FileNotFoundError)


def silu_and_mul_torch(x: torch.Tensor):
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]
