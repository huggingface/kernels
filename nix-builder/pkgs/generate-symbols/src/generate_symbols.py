"""Inspect a built kernel's public functions and layer classes into symbols.json.

Run this in the build's Python environment, with the kernel's runtime
dependencies and the kernels package available. The build must include its
metadata.json. Importing a kernel executes its initialization code.
The inspection itself does not call exported functions or instantiate classes.
"""

import argparse
import inspect
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar

from kernels._rust import (
    Function,
    Layer,
    LayerAttributes,
    Parameter,
    ParameterKind,
    Signature,
    Symbols,
)


T = TypeVar("T")


def describe_signature(obj: Any) -> Signature | None:
    """Describe inspect.Signature without evaluating string annotations."""
    try:
        signature = inspect.signature(obj, eval_str=False)
    except (TypeError, ValueError):
        # Some extension functions and callable objects expose no signature.
        return None

    return Signature(
        [
            Parameter(
                parameter.name,
                getattr(ParameterKind, parameter.kind.name),
                default=(
                    None
                    if parameter.default is inspect.Parameter.empty
                    else repr(parameter.default)
                ),
                annotation=(
                    None
                    if parameter.annotation is inspect.Parameter.empty
                    else inspect.formatannotation(parameter.annotation)
                ),
            )
            for parameter in signature.parameters.values()
        ],
        return_annotation=(
            None
            if signature.return_annotation is inspect.Signature.empty
            else inspect.formatannotation(signature.return_annotation)
        ),
    )


def describe_function(name: str, obj: Any) -> Function:
    """Describe a public function."""
    return Function(
        name,
        obj.__qualname__,
        obj.__module__,
        doc=inspect.getdoc(obj),
        signature=describe_signature(obj),
    )


def describe_layer(name: str, obj: Any) -> Layer:
    """Describe a public layer class."""
    flags = {
        attribute: value
        if isinstance(value := getattr(obj, attribute, None), bool)
        else None
        for attribute in ("has_backward", "can_torch_compile")
    }
    return Layer(
        name,
        obj.__qualname__,
        obj.__module__,
        LayerAttributes(**flags),
        doc=inspect.getdoc(obj),
        signature=describe_signature(obj),
    )


def describe_exports(
    module: ModuleType,
    predicate: Callable[[Any], bool],
    describe: Callable[[str, Any], T],
) -> list[T]:
    """Select public exports of the requested kind, preserving __all__ order."""
    exports = getattr(module, "__all__", ())
    if not isinstance(exports, (list, tuple)) or not all(
        isinstance(export, str) for export in exports
    ):
        raise ValueError(
            f"{module.__name__}.__all__ must be a list or tuple of strings"
        )
    symbols = []
    for name in dict.fromkeys(exports):
        if name.startswith("_") or name == "layers":
            continue
        try:
            obj = getattr(module, name)
        except AttributeError as error:
            raise ValueError(
                f"{module.__name__}.__all__ names a missing symbol: {name!r}"
            ) from error
        if not predicate(obj):
            continue
        if "_private_for_testing" in obj.__module__.split("."):
            continue
        symbols.append(describe(name, obj))
    return symbols


def generate_symbols(module: ModuleType) -> Symbols:
    """Describe top-level functions and optional layers, each scoped by __all__."""
    layers = getattr(module, "layers", None)
    return Symbols(
        module.__name__,
        describe_exports(module, inspect.isfunction, describe_function),
        describe_exports(layers, inspect.isclass, describe_layer)
        if inspect.ismodule(layers)
        else [],
    )


def load_kernel_with_paths(
    kernel_dir: Path, kernel_deps: Path, *, backend: str | None = None
) -> ModuleType:
    """Load a kernel, resolving its kernel dependencies from local paths.

    This is used in the Nix build sandbox, since there is no network access to
    download dependencies.
    """
    from kernels.hf_hub import get_hf_api
    from kernels.load import get_kernel_with_resolver
    from kernels.resolve import (
        KernelDependency,
        KernelPaths,
        KernelPathsResolver,
        KernelVersion,
        RepoPathsResolver,
        SequentialResolver,
    )
    from kernels.validate import (
        AllKernelValidator,
        AllMetadataValidator,
        default_metadata_validators,
    )

    kernel_paths = KernelPaths.from_json(kernel_deps.read_text(encoding="utf-8"))
    repo_id = str(kernel_dir)
    resolvers = [
        RepoPathsResolver(local_kernels={repo_id: kernel_dir}),
        KernelPathsResolver(kernel_paths=kernel_paths),
    ]

    return get_kernel_with_resolver(
        api=get_hf_api(),
        backend=backend,
        kernel=KernelDependency(repo_id=repo_id, version=KernelVersion.Version(0)),
        resolver=SequentialResolver(resolvers=resolvers),
        kernel_validator=AllKernelValidator(validators=[]),
        metadata_validator=AllMetadataValidator(
            validators=default_metadata_validators()
        ),
    )


def load_kernel(
    kernel_dir: Path, *, backend: str | None = None, kernel_deps: Path | None = None
) -> ModuleType:
    if kernel_deps is not None:
        return load_kernel_with_paths(kernel_dir, kernel_deps, backend=backend)

    from kernels import get_local_kernel

    return get_local_kernel(kernel_dir, backend=backend)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kernel_dir",
        type=Path,
        help="Local kernel repository or build variant containing metadata.json",
    )
    parser.add_argument(
        "--backend", help="Backend to select when loading a local kernel repository"
    )
    parser.add_argument(
        "--kernel-deps",
        type=Path,
        help=("JSON file mapping kernel dependencies to local paths."),
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination symbols.json"
    )
    args = parser.parse_args()

    module = load_kernel(
        args.kernel_dir, backend=args.backend, kernel_deps=args.kernel_deps
    )
    # Finish inspection and serialization before touching an existing output file.
    content = generate_symbols(module).to_json() + "\n"
    args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
