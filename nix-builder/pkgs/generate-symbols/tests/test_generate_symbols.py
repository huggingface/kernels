import importlib
from types import ModuleType

import generate_symbols as generator
import pytest
from kernels._rust import ParameterKind, Symbols


@pytest.fixture
def kernel():
    """A small kernel exporting one function and one layer."""

    def relu(x: int) -> int:
        """Apply ReLU."""
        raise AssertionError("Inspection must not call the function")

    class ReLU:
        has_backward = True
        can_torch_compile = False

        def __init__(self, size: int = 4):
            raise AssertionError("Inspection must not instantiate the layer")

    layers = ModuleType("example.layers")
    layers.ReLU = ReLU
    layers.__all__ = ["ReLU"]

    module = ModuleType("example")
    module.relu = relu
    module.layers = layers
    module.__all__ = ["relu", "layers"]
    return module


def test_public_function_is_included(kernel):
    result = generator.generate_symbols(kernel)

    assert len(result.functions) == 1
    function = result.functions[0]
    assert function.name == "relu"
    assert function.doc == "Apply ReLU."


def test_public_layer_is_included(kernel):
    result = generator.generate_symbols(kernel)

    assert len(result.layers) == 1
    layer = result.layers[0]
    assert layer.name == "ReLU"
    assert layer.attributes.has_backward is True
    assert layer.attributes.can_torch_compile is False


def test_symbols_not_in_all_are_excluded(kernel):
    kernel.helper = kernel.relu
    kernel.layers.OtherLayer = kernel.layers.ReLU

    result = generator.generate_symbols(kernel)

    assert [function.name for function in result.functions] == ["relu"]
    assert [layer.name for layer in result.layers] == ["ReLU"]


def test_underscore_names_are_excluded_even_when_exported(kernel):
    kernel._helper = kernel.relu
    kernel.__all__.append("_helper")
    kernel.layers._HiddenLayer = kernel.layers.ReLU
    kernel.layers.__all__.append("_HiddenLayer")

    result = generator.generate_symbols(kernel)

    assert [function.name for function in result.functions] == ["relu"]
    assert [layer.name for layer in result.layers] == ["ReLU"]


def test_function_from_private_testing_module_is_excluded(kernel):
    # A public export name must not expose a private testing implementation.
    kernel.relu.__module__ = "example._private_for_testing.helpers"

    result = generator.generate_symbols(kernel)

    assert result.functions == []
    assert [layer.name for layer in result.layers] == ["ReLU"]


def test_layer_from_private_testing_module_is_excluded(kernel):
    kernel.layers.ReLU.__module__ = "example._private_for_testing"

    result = generator.generate_symbols(kernel)

    assert result.layers == []
    assert [function.name for function in result.functions] == ["relu"]


def test_functions_in_layers_are_not_layers(kernel):
    kernel.layers.helper = kernel.relu
    kernel.layers.__all__.append("helper")

    result = generator.generate_symbols(kernel)

    assert [layer.name for layer in result.layers] == ["ReLU"]


def test_layers_are_optional(kernel, monkeypatch):
    del kernel.layers
    kernel.__all__ = ["relu"]
    kernel.__path__ = []  # Model a package without an exposed layers module.

    def unexpected_import(name):
        pytest.fail(f"Inspection should not import {name}")

    monkeypatch.setattr(importlib, "import_module", unexpected_import)

    result = generator.generate_symbols(kernel)

    assert [function.name for function in result.functions] == ["relu"]
    assert result.layers == []


def test_layers_need_not_appear_in_package_all(kernel):
    kernel.__all__ = ["relu"]

    result = generator.generate_symbols(kernel)

    assert [layer.name for layer in result.layers] == ["ReLU"]


def test_parameter_kinds_are_preserved():
    def function(x, /, scale, *args, out=None, **kwargs):
        pass

    signature = generator.describe_signature(function)
    parameters = signature.parameters

    assert [parameter.name for parameter in parameters] == [
        "x",
        "scale",
        "args",
        "out",
        "kwargs",
    ]
    assert [parameter.kind for parameter in parameters] == [
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
        ParameterKind.VAR_POSITIONAL,
        ParameterKind.KEYWORD_ONLY,
        ParameterKind.VAR_KEYWORD,
    ]


def test_missing_default_differs_from_explicit_none():
    def function(x, out=None):
        pass

    signature = generator.describe_signature(function)
    x, out = signature.parameters

    assert x.default is None
    assert out.default == "None"
    assert x.annotation is None
    assert signature.return_annotation is None


def test_string_annotations_are_not_evaluated():
    def function(x: "UndefinedTensor") -> "UndefinedTensor":  # noqa: F821
        pass

    signature = generator.describe_signature(function)

    assert signature.parameters[0].annotation == "'UndefinedTensor'"
    assert signature.return_annotation == "'UndefinedTensor'"


def test_layer_constructor_signature_is_included(kernel):
    signature = generator.describe_signature(kernel.layers.ReLU)

    (parameter,) = signature.parameters
    assert parameter.name == "size"
    assert parameter.kind == ParameterKind.POSITIONAL_OR_KEYWORD
    assert parameter.default == "4"
    assert parameter.annotation == "int"


def test_unavailable_signature_is_null(kernel):
    kernel.layers.ReLU.__signature__ = "invalid signature"

    result = generator.generate_symbols(kernel)

    assert result.layers[0].signature is None


def test_inherited_layer_flags_are_included(kernel):
    class ChildLayer(kernel.layers.ReLU):
        pass

    kernel.layers.ChildLayer = ChildLayer
    kernel.layers.__all__ = ["ChildLayer"]

    result = generator.generate_symbols(kernel)

    attributes = result.layers[0].attributes
    assert attributes.has_backward is True
    assert attributes.can_torch_compile is False


def test_missing_layer_flags_are_unknown(kernel):
    del kernel.layers.ReLU.has_backward
    del kernel.layers.ReLU.can_torch_compile

    result = generator.generate_symbols(kernel)

    attributes = result.layers[0].attributes
    assert attributes.has_backward is None
    assert attributes.can_torch_compile is None


def test_result_can_be_written_as_json(kernel):
    result = generator.generate_symbols(kernel)

    assert result.module == "example"
    assert Symbols.from_bytes(result.to_json().encode()) == result


def test_kernel_deps_selects_path_based_loading(kernel, monkeypatch, tmp_path):
    calls = []

    def load_kernel_with_paths(kernel_dir, kernel_deps, *, backend=None):
        calls.append((kernel_dir, kernel_deps, backend))
        return kernel

    monkeypatch.setattr(generator, "load_kernel_with_paths", load_kernel_with_paths)
    output = tmp_path / "symbols.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate-symbols",
            "--kernel-deps",
            str(tmp_path / "deps.json"),
            "--output",
            str(output),
            str(tmp_path / "variant"),
        ],
    )

    generator.main()

    assert calls == [(tmp_path / "variant", tmp_path / "deps.json", None)]
    expected = generator.generate_symbols(kernel).to_json() + "\n"
    assert output.read_text() == expected
    assert Symbols.read_from_file(output) == generator.generate_symbols(kernel)
