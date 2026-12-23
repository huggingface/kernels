import logging
import os
import platform
from dataclasses import dataclass

from huggingface_hub import HfApi, constants, get_token
from huggingface_hub.errors import HfHubHTTPError

from kernels._internals._system import glibc_version
from kernels._internals.backends import _select_backend
from kernels._internals.compat import has_torch, has_tvm_ffi
from kernels._rust import Oid

logger = logging.getLogger(__name__)


def _platform() -> str:
    cpu = platform.machine()
    os = platform.system().lower()

    if os == "darwin":
        cpu = "aarch64" if cpu == "arm64" else cpu
    elif os == "windows":
        cpu = "x86_64" if cpu == "AMD64" else cpu

    return f"{cpu}-{os}"


def _get_hf_api(user_agent: str | dict | None = None) -> HfApi:
    """Returns an instance of HfApi with proper settings."""

    from kernels import __version__

    if constants.HF_HUB_DISABLE_TELEMETRY:
        return HfApi(library_name="kernels", library_version=__version__, user_agent=None)

    parts: list[str] = []

    # User-defined info
    if isinstance(user_agent, dict):
        parts.extend(f"{k}/{v}" for k, v in user_agent.items())
    elif isinstance(user_agent, str) and user_agent:
        parts.append(user_agent)

    # System info
    python = ".".join(platform.python_version_tuple()[:2])
    backend = _select_backend(None).variant_str
    parts.extend(
        [
            f"kernels/{__version__}",
            f"python/{python}",
            f"backend/{backend}",
            f"platform/{_platform()}",
            "file_type/kernel",
        ]
    )

    if has_torch:
        import torch

        parts.append(f"torch/{torch.__version__}")
    if has_tvm_ffi:
        import tvm_ffi

        parts.append(f"tvm-ffi/{tvm_ffi.__version__}")

    # Add glibc version if available
    glibc = glibc_version()
    if glibc is not None:
        parts.append(f"glibc/{glibc}")

    return HfApi(library_name="kernels", library_version=__version__, user_agent="; ".join(parts))


def _get_cache_dir() -> str | None:
    """The kernels cache directory, or `None` to use the Hub's default.

    This re-reads the envvar on every call, so that we can mock it in tests."""
    return os.environ.get("KERNELS_CACHE", None)


@dataclass(frozen=True)
class RepoInfo:
    """
    This dataclass stores the origin of the kernel.

    The following fields are available:

    - `repo_id` (`str`): the Hub repository containing the kernel.
    - `revision` (`Oid`): the commit of the kernel.
    """

    repo_id: str
    revision: Oid


def _check_trust_remote_code(repo_id: str, local_files_only: bool, trust_remote_code: bool | list[str]) -> None:
    """Check whether a kernel repository is trusted.

    When ``trust_remote_code`` is ``False`` (the default), only repositories
    whose publisher organization has ``trustedKernelPublisher`` enabled on the
    Hub are allowed. Repositories from untrusted publishers will raise a
    ``ValueError``.

    When ``trust_remote_code`` is ``True``, all repositories are allowed.

    When ``trust_remote_code`` is a list of strings, it is treated as an
    allowlist of repository IDs. Only repositories in the list and repositories
    from trusted publishers are allowed.

    - HTTP 401 errors are re-raised with authentication guidance.
    - HTTP 429 (rate limited) errors are reraised with the suggestion to
      authenticate when not authenticated.
    - 5xx (server) errors are re-raised with a note that the check can be
      retried later.
    """
    if trust_remote_code is True:
        return

    if isinstance(trust_remote_code, list) and repo_id in trust_remote_code:
        return

    if local_files_only:
        # Publisher trust cannot be verified offline. The user opted into
        # offline mode and the kernel must already be in the local cache,
        # so trust was established when it was originally downloaded.
        logger.warning(
            f"Skipping publisher trust check for '{repo_id}' because Hugging Face Hub is in offline mode.",
            stacklevel=3,
        )
        return

    publisher = repo_id.split("/", 1)[0]

    try:
        info = _get_hf_api().get_organization_overview(publisher)
    except Exception as e:
        if isinstance(e, HfHubHTTPError) and e.response is not None and e.response.status_code == 401:
            e.append_to_message(
                f"\nHugging Face Hub authentication failed while checking the publisher of kernel repository '{repo_id}'. "
                "Your token may be invalid or expired. Run `hf auth login` to log in again. "
                "If `HF_TOKEN` is set, update or unset it."
            )
            raise
        if isinstance(e, HfHubHTTPError) and e.response is not None and e.response.status_code == 429:
            message = (
                f"\nHugging Face Hub rate limit exceeded while checking the publisher of kernel repository '{repo_id}'. "
                "Try again later."
            )
            if get_token() is None:
                message += " Authenticating raises the rate limit: run `hf auth login` or set the `HF_TOKEN` environment variable."
            e.append_to_message(message)
            raise
        if isinstance(e, HfHubHTTPError) and e.response is not None and e.response.status_code >= 500:
            e.append_to_message(
                f"\nHugging Face Hub is temporarily unavailable while checking the publisher of kernel repository '{repo_id}'. "
                "Try again later."
            )
            raise
        raise ValueError(
            f"Kernel repository '{repo_id}' could not verify publisher trust status. "
            "Set trust_remote_code=True or add the repository ID to the trust_remote_code allowlist "
            "to allow loading kernels from untrusted sources."
        ) from e

    if getattr(info, "trustedKernelPublisher", False):
        return

    raise ValueError(
        f"Kernel repository '{repo_id}' is not from a trusted publisher. "
        "Set trust_remote_code=True or add the repository ID to the trust_remote_code allowlist "
        "to allow loading kernels from untrusted sources."
    )
