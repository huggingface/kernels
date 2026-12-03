use crate::{ops, python, recipe, workspace::Workspace};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[test]
fn recipe_basic_statement() {
    let parsed = recipe::parse("delete in=\".github/**\"  // trailing comment\n").unwrap();
    assert_eq!(parsed.ops.len(), 1);
    assert_eq!(parsed.ops[0].op, "delete");
    assert_eq!(parsed.ops[0].take_args().take("in").unwrap(), ".github/**");
    assert_eq!(parsed.ops[0].line, 1);
}

#[test]
fn replace_defaults_to_one_match() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("a.py".into(), b"before\n".to_vec()),
        ("b.py".into(), b"before\n".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "replace in=\"*.py\" find=\"before\" with=\"after\"\n",
    );
    assert_eq!(ws.get_text("a.py").unwrap(), "after\n");
    assert_eq!(ws.get_text("b.py").unwrap(), "after\n");
}

#[test]
fn recipe_escapes_and_typed_values() {
    let parsed =
        recipe::parse(r#"replace in="f" find="a\nb\t\"q\"\\" with="" count=3 flag=#true"#).unwrap();
    let mut args = parsed.ops[0].take_args();
    assert_eq!(args.take("find").unwrap(), "a\nb\t\"q\"\\");
    assert_eq!(args.take("with").unwrap(), "");
    assert_eq!(args.take_usize("count").unwrap(), 3);
    assert_eq!(args.take("flag").unwrap(), "true");
}

#[test]
fn recipe_multiline_raw_string_boundary_newlines() {
    let parsed = recipe::parse(
        "replace in=\"f\" count=1 with=#\"\"\"\n\nno \\n escape \"quoted\"\n\n\"\"\"# find=\"x\"\n",
    )
    .unwrap();
    let mut args = parsed.ops[0].take_args();
    assert_eq!(args.take("with").unwrap(), "\nno \\n escape \"quoted\"\n");
    assert_eq!(args.take("find").unwrap(), "x");
}

#[test]
fn recipe_multiline_without_trailing_newline() {
    let parsed =
        recipe::parse("expect in=\"f\" count=1 find=#\"\"\"\n\nvoid\nf(int x) {\n\"\"\"#\n")
            .unwrap();
    let mut args = parsed.ops[0].take_args();
    assert_eq!(args.take("find").unwrap(), "\nvoid\nf(int x) {");
}

#[test]
fn recipe_comments_blanks_and_line_numbers() {
    let parsed = recipe::parse("// header\n\nmove from=\"a\" to=\"b\"\n\n// tail\n").unwrap();
    assert_eq!(parsed.ops.len(), 1);
    assert_eq!(parsed.ops[0].line, 3);
}

#[test]
fn recipe_rejects_duplicate_and_unknown_args() {
    let err = recipe::parse("delete in=\"a\" in=\"b\"\n")
        .err()
        .expect("duplicate arguments are rejected")
        .to_string();
    assert!(err.contains("duplicate argument"), "{err}");
    let parsed = recipe::parse("delete in=\"a\" bogus=\"b\"\n").unwrap();
    let mut args = parsed.ops[0].take_args();
    args.take("in").unwrap();
    assert!(args.finish().is_err());
}

#[test]
fn recipe_rejects_foreign_kdl_shapes() {
    // KDL allows these shapes; the recipe language does not.
    for (text, what) in [
        ("delete \"a\"\n", "positional"),
        ("delete in=\"a\" { child; }\n", "children"),
        ("delete in=(glob)\"a\"\n", "type annotation"),
        ("manifest version=1.5\n", "float value"),
    ] {
        assert!(recipe::parse(text).is_err(), "{what} should be rejected");
    }
}

#[test]
fn recipe_version_header_is_consumed_not_run() {
    let parsed = recipe::parse("recipe version=1\ndelete in=\"a\"\n").unwrap();
    assert_eq!(parsed.version, Some(1));
    assert_eq!(parsed.ops.len(), 1);
    assert_eq!(parsed.ops[0].op, "delete");
    assert_eq!(parsed.ops[0].line, 2);
}

#[test]
fn recipe_without_header_has_no_declared_version() {
    let parsed = recipe::parse("delete in=\"a\"\n").unwrap();
    assert_eq!(parsed.version, None);
    assert_eq!(parsed.effective_version(), recipe::VERSION);
}

#[test]
fn recipe_version_rejects_unknown_and_misplaced_headers() {
    let err = |text: &str| recipe::parse(text).err().unwrap().to_string();
    assert!(err("recipe version=99\n").contains("this kernel-port implements version 1"));
    assert!(err("recipe version=0\n").contains("this kernel-port implements version 1"));
    assert!(err("delete in=\"a\"\nrecipe version=1\n").contains("must be the first"));
    assert!(err("recipe\n").contains("requires argument version"));
    assert!(err("recipe version=1 name=\"x\"\n").contains("does not take an argument named"));
}

#[test]
fn relativize_dots_formula() {
    let src = "from pkg.core import base\nfrom pkg.core.base import Base\nfrom pkg.utils import x\nfrom os.path import join\n";
    let (out, n) = python::relativize_source("f.py", src, &["pkg", "core"])
        .unwrap()
        .unwrap();
    assert_eq!(n, 3);
    assert_eq!(
        out,
        "from . import base\nfrom .base import Base\nfrom ..utils import x\nfrom os.path import join\n"
    );
}

#[test]
fn relativize_from_package_root_preserves_full_module_path() {
    let src = "from pkg.ops import base\nfrom pkg.ops.base import Base\nfrom pkg.utils import x\n";
    let (out, n) =
        python::relativize_source_from_root("pkg/ops/core/engine.py", src, &["pkg", "ops", "core"])
            .unwrap()
            .unwrap();
    assert_eq!(n, 3);
    assert_eq!(
        out,
        "from ...ops import base\nfrom ...ops.base import Base\nfrom ...utils import x\n"
    );
}

#[test]
fn relativize_preserves_comments_and_layout() {
    let src = "from pkg.a import (\n    x,  # keep\n)\n";
    let (out, _) = python::relativize_source("f.py", src, &["pkg"])
        .unwrap()
        .unwrap();
    assert_eq!(out, "from .a import (\n    x,  # keep\n)\n");
}

#[test]
fn relativize_untouched_returns_none() {
    let src = "import os\nfrom .a import b\n";
    assert!(
        python::relativize_source("f.py", src, &["pkg"])
            .unwrap()
            .is_none()
    );
}

#[test]
// infer_device is a text prefix of infer_device_arch: each statement has to be
// spliced on its own boundaries.
fn remap_prefix_and_boundary_collision() {
    let src = "from liger_kernel.utils import infer_device\nfrom liger_kernel.utils import infer_device_arch\n";
    let from: python::DottedPath = "liger_kernel.utils".parse().unwrap();
    let to: python::DottedPath = "liger_kernels._liger_utils".parse().unwrap();
    let (out, n) = python::remap_source("f.py", src, &from, &to)
        .unwrap()
        .unwrap();
    assert_eq!(n, 2);
    assert_eq!(
        out,
        "from liger_kernels._liger_utils import infer_device\nfrom liger_kernels._liger_utils import infer_device_arch\n"
    );
}

#[test]
fn remap_does_not_touch_other_prefixes() {
    let src = "from liger_kernel.ops.rms_norm import f\n";
    let from: python::DottedPath = "liger_kernel.utils".parse().unwrap();
    let to: python::DottedPath = "x".parse().unwrap();
    assert!(
        python::remap_source("f.py", src, &from, &to)
            .unwrap()
            .is_none()
    );
}

#[test]
fn remap_aliased_plain_imports() {
    let src = "import interface as si, os\n";
    let from: python::DottedPath = "interface".parse().unwrap();
    let to: python::DottedPath = "msa.interface".parse().unwrap();
    let err = python::remap_source("f.py", src, &from, &to)
        .unwrap_err()
        .to_string();
    assert!(err.contains("shares a statement"), "{err}");

    let src = "import interface as si\nimport interface.sub  as  s;\nimport other as o\n";
    let (out, n) = python::remap_source("f.py", src, &from, &to)
        .unwrap()
        .unwrap();
    assert_eq!(n, 2);
    assert_eq!(
        out,
        "import msa.interface as si\nimport msa.interface.sub  as  s;\nimport other as o\n"
    );

    // Without an alias the import binds `interface`; remapping would rebind it.
    let err = python::remap_source("f.py", "import interface\n", &from, &to)
        .unwrap_err()
        .to_string();
    assert!(err.contains("binds `interface`"), "{err}");
}

#[test]
fn convert_unaliased_import_rewrites_its_uses() {
    let prefix: python::DottedPath = "quack".parse().unwrap();
    let src = "import quack.activation\nfrom quack.copy_utils import c\n\n\ndef f(x):\n    # quack.activation.relu\n    return quack.activation.relu(x) + quack.activation.gelu(x)\n";
    let (out, n) = python::convert_imports_source("f.py", src, &prefix)
        .unwrap()
        .unwrap();
    assert_eq!(n, 1);
    // Only exact attribute chains are rewritten; comments are left alone.
    assert!(out.starts_with("from quack import activation\nfrom quack.copy_utils import c\n"));
    assert!(out.contains("# quack.activation.relu\n    return activation.relu(x)"));

    let src = "import quack.activation\n\nx = quack.activation.relu\n";
    let (out, _) = python::convert_imports_source("f.py", src, &prefix)
        .unwrap()
        .unwrap();
    assert_eq!(out, "from quack import activation\n\nx = activation.relu\n");

    // Another use of the package binding would be left dangling.
    let src = "import quack.activation\n\nx = quack.activation.relu\ny = quack.other\n";
    let err = python::convert_imports_source("f.py", src, &prefix)
        .unwrap_err()
        .to_string();
    assert!(err.contains("1 use(s) of `quack`"), "{err}");

    // The leaf name must not already be in use.
    let src = "import quack.activation\n\ndef f(activation):\n    return quack.activation.relu(activation)\n";
    let err = python::convert_imports_source("f.py", src, &prefix)
        .unwrap_err()
        .to_string();
    assert!(err.contains("already uses"), "{err}");
}

#[test]
fn splice_skips_imports_in_strings_and_comments() {
    let src = "from pkg.a import b\ns = \"from pkg.a import b\"\n# from pkg.a import b\n";
    let (out, n) = python::relativize_source("f.py", src, &["pkg"])
        .unwrap()
        .unwrap();
    assert_eq!(n, 1);
    assert_eq!(
        out,
        "from .a import b\ns = \"from pkg.a import b\"\n# from pkg.a import b\n"
    );

    // The einops case: a test that embeds the package import in a script.
    let src = "import einops\n\nsrc = \"\"\"\nimport einops\nprint(einops)\n\"\"\"\n\ndef test_x():\n    import einops\n    assert einops.rearrange\n";
    let (out, n) = python::kernelize_imports_source(
        "t.py",
        src,
        "einops",
        "einops",
        "kernels-community/einops",
        1,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(n, 2);
    assert_eq!(
        out,
        "import kernels\neinops = kernels.get_kernel(\"kernels-community/einops\", version=1)\n\nsrc = \"\"\"\nimport einops\nprint(einops)\n\"\"\"\n\ndef test_x():\n    assert einops.rearrange\n"
    );
}

#[test]
fn splice_does_not_match_inside_a_from_import() {
    // `import b` is a substring of `from a import b`, but not a statement there.
    let src = "from pkg import b\nimport b\n";
    let (out, n) = python::relativize_source("f.py", src, &["pkg"])
        .unwrap()
        .unwrap();
    assert_eq!((out.as_str(), n), ("from . import b\nimport b\n", 1));
}

#[test]
fn imports_inside_functions_are_rewritten() {
    let src = "def f():\n    from pkg.a import b\n    return b\n";
    let (out, _) = python::relativize_source("f.py", src, &["pkg"])
        .unwrap()
        .unwrap();
    assert_eq!(out, "def f():\n    from .a import b\n    return b\n");
}

#[test]
fn ensure_import_appends_after_module_initialization() {
    let src = "\"\"\"docs\"\"\"\n\nVALUE = 1\nfrom .packing import pack\n";
    let (out, n) = python::ensure_import_source("pkg/__init__.py", src, ".", "array_api")
        .unwrap()
        .unwrap();
    assert_eq!(n, 1);
    assert_eq!(
        out,
        "\"\"\"docs\"\"\"\n\nVALUE = 1\nfrom .packing import pack\nfrom . import array_api\n"
    );
}

#[test]
fn ensure_import_recognizes_an_existing_name_in_a_group() {
    let src = "from . import other, array_api  # public modules\n";
    assert!(
        python::ensure_import_source("pkg/__init__.py", src, ".", "array_api")
            .unwrap()
            .is_none()
    );
}

#[test]
fn ensure_import_rejects_duplicate_names_in_one_group() {
    let src = "from . import array_api, array_api\n";
    let err = python::ensure_import_source("pkg/__init__.py", src, ".", "array_api")
        .unwrap_err()
        .to_string();
    assert!(err.contains("satisfied by 2 top-level imports"), "{err}");
}

#[test]
fn ensure_import_ignores_nested_imports_and_preserves_no_final_newline() {
    let src = "def load():\n    from . import array_api\n";
    let (out, _) = python::ensure_import_source("pkg/__init__.py", src, ".", "array_api")
        .unwrap()
        .unwrap();
    assert_eq!(
        out,
        "def load():\n    from . import array_api\nfrom . import array_api\n"
    );

    let (out, _) = python::ensure_import_source("pkg/__init__.py", "VALUE = 1", ".", "array_api")
        .unwrap()
        .unwrap();
    assert_eq!(out, "VALUE = 1\nfrom . import array_api");
}

#[test]
fn ensure_import_recipe_pins_changes() {
    let original = BTreeMap::from([("pkg/__init__.py".into(), b"VALUE = 1\n".to_vec())]);
    let mut ws = Workspace::from_files(original.clone());
    run_recipe(
        &mut ws,
        "ensure_import in=\"pkg/__init__.py\" from=\".\" name=\"array_api\" changes=1\n",
    );
    assert_eq!(
        ws.get_text("pkg/__init__.py").unwrap(),
        "VALUE = 1\nfrom . import array_api\n"
    );

    let mut ws = Workspace::from_files(original);
    let err = run_recipe_err(
        &mut ws,
        "ensure_import in=\"pkg/__init__.py\" from=\".\" name=\"array_api\" changes=0\n",
    );
    assert!(
        err.contains("expected exactly 0 change(s) but made 1"),
        "{err}"
    );
}

fn kernelize(src: &str, binding: &str) -> String {
    python::kernelize_imports_source(
        "tests/test_x.py",
        src,
        "einops",
        binding,
        "kernels-community/einops",
        1,
        true,
    )
    .unwrap()
    .unwrap()
    .0
}

#[test]
fn kernelize_imports_binds_the_kernel_once_and_uses_attributes() {
    let src = concat!(
        "import os\n",
        "import einops\n",
        "import einops.layers\n",
        "import einops as eo\n",
        "import einops.layers.torch as torch_layers\n",
        "from einops.parsing import ParsedExpression, _ellipsis as ell  # parsing\n",
        "from . import helpers\n",
        "def load():\n",
        "    from einops.layers.torch import Rearrange as R, Reduce\n",
        "    from einops import array_api as AA\n",
        "    import einops\n",
        "    return R, Reduce, AA\n",
        "class TestX:\n",
        "    def test_m(self):\n",
        "        from einops import rearrange\n",
        "        return rearrange\n",
    );
    let (out, n) = python::kernelize_imports_source(
        "tests/test_x.py",
        src,
        "einops",
        "einops",
        "kernels-community/einops",
        1,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(n, 9);
    assert_eq!(
        out,
        concat!(
            "import os\n",
            "import kernels\n",
            "einops = kernels.get_kernel(\"kernels-community/einops\", version=1)\n",
            "eo = einops\n",
            "torch_layers = einops.layers.torch\n",
            "ParsedExpression = einops.parsing.ParsedExpression\n",
            "ell = einops.parsing._ellipsis  # parsing\n",
            "from . import helpers\n",
            "def load():\n",
            "    R, Reduce = einops.layers.torch.Rearrange, einops.layers.torch.Reduce\n",
            "    AA = einops.array_api\n",
            "    return R, Reduce, AA\n",
            "class TestX:\n",
            "    def test_m(self):\n",
            "        rearrange = einops.rearrange\n",
            "        return rearrange\n",
        )
    );
    assert!(!out.contains("importlib"));
    assert!(
        python::absolute_self_imports("tests/test_x.py", &out, "einops")
            .unwrap()
            .is_empty()
    );
}

#[test]
fn kernelize_imports_custom_binding_rebinds_the_package_name() {
    let out = kernelize(
        "\"\"\"docs\"\"\"\nimport os\nfrom einops import _backends\nimport einops\n",
        "_einops",
    );
    assert_eq!(
        out,
        concat!(
            "\"\"\"docs\"\"\"\nimport os\n",
            "import kernels\n",
            "_einops = kernels.get_kernel(\"kernels-community/einops\", version=1)\n",
            "_backends = _einops._backends\n",
            "einops = _einops\n",
        )
    );
}

#[test]
fn kernelize_imports_binds_at_the_top_when_only_nested_imports_exist() {
    let out = kernelize(
        "\"\"\"docs\"\"\"\nfrom __future__ import annotations\nimport os\ndef f():\n    from einops import rearrange\n",
        "einops",
    );
    assert_eq!(
        out,
        concat!(
            "\"\"\"docs\"\"\"\nfrom __future__ import annotations\n",
            "import kernels\n",
            "einops = kernels.get_kernel(\"kernels-community/einops\", version=1)\n",
            "import os\ndef f():\n    rearrange = einops.rearrange\n",
        )
    );
}

#[test]
fn kernelize_imports_keeps_one_statement_when_sharing_a_line() {
    let out = kernelize(
        "import os; from einops import a, b\nif x: from einops import c, d\n",
        "einops",
    );
    assert!(out.contains("import os; a, b = einops.a, einops.b\n"));
    assert!(out.contains("if x: c, d = einops.c, einops.d\n"));
}

#[test]
fn kernelize_imports_uses_one_form_for_repeated_import_text() {
    let out = kernelize(
        "from einops import a, b\nfrom einops import c\ndef f():\n    from einops import a, b\n    from einops import c\n",
        "einops",
    );
    assert!(out.contains("version=1)\na, b = einops.a, einops.b\nc = einops.c\ndef f():\n    a, b = einops.a, einops.b\n    c = einops.c\n"));
}

#[test]
fn kernelize_imports_rewrites_parenthesized_imports() {
    let out = kernelize(
        concat!(
            "from einops import (\n    rearrange,\n    reduce as red,\n)\n",
            "def f():\n    from einops.layers import (\n        Rearrange,\n        Reduce,\n    )\n",
        ),
        "einops",
    );
    assert_eq!(
        out,
        concat!(
            "import kernels\n",
            "einops = kernels.get_kernel(\"kernels-community/einops\", version=1)\n",
            "rearrange = einops.rearrange\n",
            "red = einops.reduce\n",
            "def f():\n",
            "    Rearrange, Reduce = einops.layers.Rearrange, einops.layers.Reduce\n",
        )
    );
}

#[test]
fn kernelize_imports_can_skip_the_arch_check() {
    let (out, _) = python::kernelize_imports_source(
        "tests/test_x.py",
        "from einops import rearrange\n",
        "einops",
        "einops",
        "kernels-community/einops",
        1,
        false,
    )
    .unwrap()
    .unwrap();
    assert!(out.contains(
        "einops = kernels.get_kernel(\"kernels-community/einops\", version=1, check_arch=False)\n"
    ));
}

#[test]
fn kernelize_imports_rejects_unsafe_static_forms() {
    for (src, message) in [
        ("from einops import *\n", "wildcard import"),
        (
            "from einops import (\n    rearrange,  # keep\n    reduce,\n)\n",
            "contains a comment",
        ),
        ("import os, einops\n", "multi-name import"),
        ("import einops; import os\n", "shares its line"),
    ] {
        let err = python::kernelize_imports_source(
            "tests/test_x.py",
            src,
            "einops",
            "einops",
            "kernels-community/einops",
            1,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains(message), "{err}");
    }
}

#[test]
fn mark_tests_decorates_tests_above_existing_decorators() {
    let src = concat!(
        "from doctest import testmod\n",
        "import pytest\n",
        "\n",
        "def helper():\n",
        "    pass\n",
        "\n",
        "# comment\n",
        "def test_a():\n",
        "    def test_nested():\n",
        "        pass\n",
        "\n",
        "@pytest.mark.parametrize(\"x\", [1])\n",
        "async def test_b(x):\n",
        "    pass\n",
        "\n",
        "@pytest.mark.kernels_ci\n",
        "def test_c():\n",
        "    pass\n",
        "\n",
        "class TestD:\n",
        "    def test_e(self):\n",
        "        pass\n",
    );
    let (out, n) = python::mark_tests_source(
        "tests/test_x.py",
        src,
        "kernels_ci",
        &python::TestSelection::Exclude(BTreeSet::new()),
        &mut BTreeSet::new(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(n, 3);
    assert!(out.contains("# comment\n@pytest.mark.kernels_ci\ndef test_a():\n    def test_nested"));
    assert!(out.contains(
        "\n@pytest.mark.kernels_ci\n@pytest.mark.parametrize(\"x\", [1])\nasync def test_b"
    ));
    assert!(out.contains("\n\n@pytest.mark.kernels_ci\ndef test_c"));
    assert!(out.contains("\n@pytest.mark.kernels_ci\nclass TestD:\n    def test_e"));
    assert!(out.starts_with("from doctest import testmod\n"));
}

#[test]
fn mark_tests_requires_pytest_import() {
    let err = python::mark_tests_source(
        "tests/test_x.py",
        "def test_a():\n    pass\n",
        "kernels_ci",
        &python::TestSelection::Exclude(BTreeSet::new()),
        &mut BTreeSet::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("import pytest"), "{err}");
}

#[test]
fn mark_tests_exclude_leaves_named_tests_unmarked() {
    let src = "import pytest\n\ndef test_a():\n    pass\n\nclass TestB:\n    pass\n";
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("tests/test_x.py".into(), src.as_bytes().to_vec()),
        ("tests/test_y.py".into(), src.as_bytes().to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "mark_tests in=\"tests/*.py\" marker=\"kernels_ci\" exclude=\"TestB\" changes=2\n",
    );
    for path in ["tests/test_x.py", "tests/test_y.py"] {
        let out = ws.get_text(path).unwrap();
        assert!(out.contains("@pytest.mark.kernels_ci\ndef test_a"), "{out}");
        assert!(out.contains("\n\nclass TestB"), "{out}");
    }
}

#[test]
fn mark_tests_exclude_rejects_stale_names() {
    let mut ws = Workspace::from_files(BTreeMap::from([(
        "tests/test_x.py".into(),
        b"import pytest\n\ndef test_a():\n    pass\n".to_vec(),
    )]));
    let err = run_recipe_err(
        &mut ws,
        "mark_tests in=\"tests/*.py\" marker=\"kernels_ci\" exclude=\"test_gone\"\n",
    );
    assert!(err.contains("test_gone"), "{err}");
}

#[test]
fn mark_tests_only_marks_named_tests() {
    let src = "import pytest\n\ndef test_a():\n    pass\n\ndef test_b():\n    pass\n";
    let mut ws = ws_of(&[("tests/test_x.py", src)]);
    run_recipe(
        &mut ws,
        "mark_tests in=\"tests/*.py\" marker=\"kernels_ci\" only=\"test_b\" changes=1\n",
    );
    assert_eq!(
        ws.get_text("tests/test_x.py").unwrap(),
        "import pytest\n\ndef test_a():\n    pass\n\n@pytest.mark.kernels_ci\ndef test_b():\n    pass\n"
    );

    let mut ws = ws_of(&[("tests/test_x.py", src)]);
    let err = run_recipe_err(
        &mut ws,
        "mark_tests in=\"tests/*.py\" marker=\"kernels_ci\" only=\"test_gone\"\n",
    );
    assert!(
        err.contains("only names no test") && err.contains("test_gone"),
        "{err}"
    );

    let mut ws = ws_of(&[("tests/test_x.py", src)]);
    let err = run_recipe_err(
        &mut ws,
        "mark_tests in=\"tests/*.py\" marker=\"m\" only=\"test_a\" exclude=\"test_b\"\n",
    );
    assert!(err.contains("mutually exclusive"), "{err}");
}

#[test]
fn kernelize_imports_recipe_pins_statements() {
    let mut ws = Workspace::from_files(BTreeMap::from([(
        "tests/test_x.py".into(),
        b"from einops import rearrange\n".to_vec(),
    )]));
    run_recipe(
        &mut ws,
        "kernelize_imports in=\"tests/**\" package=\"einops\" kernel=\"kernels-community/einops\" version=1 changes=1\n",
    );
    assert!(
        ws.get_text("tests/test_x.py")
            .unwrap()
            .contains("get_kernel(\"kernels-community/einops\", version=1)")
    );
}

fn run_recipe_err(ws: &mut Workspace, recipe_text: &str) -> String {
    let parsed = recipe::parse(recipe_text).unwrap();
    let inputs = ops::Inputs::default();
    let mut facts = ops::Facts::default();
    for inv in &parsed.ops {
        match ops::build(inv, Path::new(".")).and_then(|op| op.apply(ws, &inputs, &mut facts)) {
            Ok(_) => {}
            Err(e) => return e.to_string(),
        }
    }
    panic!("recipe unexpectedly succeeded");
}

fn run_recipe(ws: &mut Workspace, recipe_text: &str) {
    let parsed = recipe::parse(recipe_text).unwrap();
    let inputs = ops::Inputs::default();
    let mut facts = ops::Facts::default();
    for inv in &parsed.ops {
        let op = ops::build(inv, Path::new(".")).unwrap();
        op.apply(ws, &inputs, &mut facts).unwrap();
    }
}

#[test]
fn manifest_torch_mode() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\" capabilities=\"9.0\"\nmanifest name=\"k\" version=1 license=\"MIT\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("backends = [\"cuda\"]"));
    assert!(toml.contains(
        "[kernel.k]\nbackend = \"cuda\"\ncuda-capabilities = [\"9.0\"]\ndepends = [\"torch\"]\nsrc = [\n    \"k/a.cu\",\n]"
    ));
}

#[test]
fn manifest_kernel_cuda_flags() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\" cuda_flags=\"-O3,--use_fast_math\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    assert!(
        ws.get_text("build.toml")
            .unwrap()
            .contains("cuda-flags = [\n    \"-O3\",\n    \"--use_fast_math\",\n]")
    );
}

#[test]
fn manifest_kernel_cuda_minver() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\" cuda_minver=\"12.9\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    assert!(
        ws.get_text("build.toml")
            .unwrap()
            .contains("backend = \"cuda\"\ncuda-minver = \"12.9\"\ndepends")
    );
}

#[test]
fn manifest_kernel_rocm_archs() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"rocm\" src=\"k/*\" rocm_archs=\"gfx90a,gfx942\"\nmanifest name=\"k\" backends=\"rocm\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    assert!(ws.get_text("build.toml").unwrap().contains(
        "backend = \"rocm\"\ndepends = [\"torch\"]\nrocm-archs = [\n    \"gfx90a\",\n    \"gfx942\",\n]\n"
    ));
}

#[test]
fn manifest_kernel_repeat_src() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\" repeat_src=\"k/a.cu\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert_eq!(toml.matches("\"k/a.cu\"").count(), 2);
}

#[test]
fn manifest_kernel_cuda_flags_preserve_doubled_comma() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\" cuda_flags=\"-O3,--ptxas-options=--verbose,,--warn-on-local-memory-usage\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    assert!(ws.get_text("build.toml").unwrap().contains(
        "cuda-flags = [\n    \"-O3\",\n    \"--ptxas-options=--verbose,--warn-on-local-memory-usage\",\n]"
    ));
}

#[test]
fn manifest_cuda_version_bounds() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"cuda\" cuda_minver=\"12.0\" cuda_maxver=\"12.9\" noarch=#true\n",
    );
    assert!(
        ws.get_text("build.toml")
            .unwrap()
            .contains("[general.cuda]\nminver = \"12.0\"\nmaxver = \"12.9\"\n")
    );
}

#[test]
fn glob_lists_keep_brace_alternates_whole() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.h".into(), b"x".to_vec()),
        ("k/a.cpp".into(), b"x".to_vec()),
        ("k/a.py".into(), b"x".to_vec()),
        ("t/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*.{h,cpp},t/*\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"t/*\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("src = [\n    \"k/a.cpp\",\n    \"k/a.h\",\n    \"t/b.cpp\",\n]"));
    assert!(!toml.contains("a.py"));
}

#[test]
fn kernel_accepts_workspace_root_include() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" include=\".\" src=\"k/*.cu\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    assert!(
        ws.get_text("build.toml")
            .unwrap()
            .contains("include = [\".\"]")
    );
}

#[test]
fn manifest_edition_stable_abi_and_multi_glob_src() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("k/b.h".into(), b"x".to_vec()),
        ("k/skip.py".into(), b"x".to_vec()),
        ("torch-ext/b.cpp".into(), b"x".to_vec()),
        ("torch-ext/b.h".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*.cu,k/*.h\"\nmanifest name=\"k\" version=1 license=\"MIT\" edition=5 backends=\"cuda\" torch_src=\"torch-ext/*.cpp,torch-ext/*.h\" stable_abi=\"cuda=2.10,rocm=2.10\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("edition = 5\nlicense = \"MIT\"\nbackends = [\"cuda\"]"));
    assert!(toml.contains("[torch.stable-abi]\ncuda = \"2.10\"\nrocm = \"2.10\"\n"));
    assert!(toml.contains("[torch]\nsrc = [\n    \"torch-ext/b.cpp\",\n    \"torch-ext/b.h\",\n]"));
    assert!(toml.contains("src = [\n    \"k/a.cu\",\n    \"k/b.h\",\n]"));
    assert!(!toml.contains("skip.py"));
}

#[test]
fn manifest_edition_6_tags_kernel_language() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/a.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*.cu\"\nmanifest name=\"k\" version=1 license=\"MIT\" edition=6 backends=\"cuda\" torch_src=\"torch-ext/*.cpp\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("[kernel.k]\nlanguage = \"cpp-cuda\"\n"));
    assert!(!toml.contains("backend = "));
}

#[test]
fn manifest_scalar_stable_abi() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/a.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*\" stable_abi_version=\"2.9\"\n",
    );
    assert!(
        ws.get_text("build.toml")
            .unwrap()
            .contains("[torch]\nstable-abi = \"2.9\"\nsrc = [")
    );
}

#[test]
fn manifest_torch_include() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/a.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*\" torch_include=\"k\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(
        toml.contains("[torch]\ninclude = [\"k\"]\nsrc = ["),
        "{toml}"
    );
}

#[test]
fn manifest_torch_include_must_exist() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/a.cpp".into(), b"x".to_vec()),
    ]));
    let err = run_recipe_err(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*\" torch_include=\"nope\"\n",
    );
    assert!(
        err.contains("include directory \"nope\" contains no files"),
        "{err}"
    );
}

#[test]
fn manifest_torch_pyext() {
    let mut ws = Workspace::from_files(BTreeMap::from([
        ("k/a.cu".into(), b"x".to_vec()),
        ("torch-ext/a.cpp".into(), b"x".to_vec()),
    ]));
    run_recipe(
        &mut ws,
        "kernel name=\"k\" backend=\"cuda\" src=\"k/*\"\nmanifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*\" torch_pyext=\"py,cuh,hpp,h\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(
        toml.contains(
            "[torch]\npyext = [\n    \"py\",\n    \"cuh\",\n    \"hpp\",\n    \"h\",\n]\nsrc = ["
        ),
        "{toml}"
    );
}

#[test]
fn manifest_noarch_mode() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"cuda,rocm\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("backends = [\n    \"cuda\",\n    \"rocm\",\n]"));
    assert!(toml.ends_with("[torch-noarch]\n\n[kernel]\n"));
}

#[test]
fn manifest_upstream_field() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"einops\" version=1 license=\"MIT\" edition=5 upstream=\"https://github.com/arogozhnikov/einops.git\" backends=\"cpu,cuda\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains(
        "edition = 5\nlicense = \"MIT\"\nupstream = \"https://github.com/arogozhnikov/einops.git\"\nbackends = ["
    ));
}

#[test]
fn manifest_general_cuda_table() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" version=0 backends=\"cuda\" python_depends=\"einops,tvm-ffi\" cuda_minver=\"12.8\" cuda_python_depends=\"nvidia-cutlass-dsl\" repo_id=\"x/k\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("python-depends = [\n    \"einops\",\n    \"tvm-ffi\",\n]\n\n[general.cuda]\nminver = \"12.8\"\npython-depends = [\"nvidia-cutlass-dsl\"]\n\n[general.hub]\n"));
}

#[test]
fn manifest_hub_branch() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"cuda\" repo_id=\"x/k\" hub_branch=\"ep-support\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("[general.hub]\nrepo-id = \"x/k\"\nbranch = \"ep-support\"\n"));
}

#[test]
fn expect_guards() {
    let mut ws = Workspace::from_files(BTreeMap::from([("a.py".into(), b"x = 1\n".to_vec())]));
    run_recipe(
        &mut ws,
        "expect in=\"*.py\" files=1\nexpect in=\"a.py\" find=\"x\" count=1\nexpect in=\"a.py\" find=\"gone\" count=0\n",
    );
    let parsed = recipe::parse("expect in=\"*.py\" files=2\n").unwrap();
    let op = ops::build(&parsed.ops[0], Path::new(".")).unwrap();
    assert!(
        op.apply(&mut ws, &ops::Inputs::default(), &mut ops::Facts::default())
            .is_err()
    );
}

#[test]
fn strip_suffix_is_fully_pinned() {
    let original = BTreeMap::from([
        ("a.h".into(), b"a\n".to_vec()),
        ("b.h".into(), b"b\n".to_vec()),
    ]);
    let mut ws = Workspace::from_files(original.clone());
    run_recipe(&mut ws, "strip_suffix in=\"*.h\" suffix=\"\\n\" files=2\n");
    assert_eq!(ws.get_text("a.h").unwrap(), "a");
    assert_eq!(ws.get_text("b.h").unwrap(), "b");

    let mut ws = Workspace::from_files(original.clone());
    let parsed = recipe::parse("strip_suffix in=\"*.h\" suffix=\"\\n\" files=1\n").unwrap();
    let op = ops::build(&parsed.ops[0], Path::new(".")).unwrap();
    assert!(
        op.apply(&mut ws, &ops::Inputs::default(), &mut ops::Facts::default())
            .unwrap_err()
            .to_string()
            .contains("expected exactly 1 file(s)")
    );

    let mut missing = original;
    missing.insert("b.h".into(), b"b".to_vec());
    let mut ws = Workspace::from_files(missing);
    let parsed = recipe::parse("strip_suffix in=\"*.h\" suffix=\"\\n\" files=2\n").unwrap();
    let op = ops::build(&parsed.ops[0], Path::new(".")).unwrap();
    assert!(
        op.apply(&mut ws, &ops::Inputs::default(), &mut ops::Facts::default())
            .unwrap_err()
            .to_string()
            .contains("does not end with pinned suffix")
    );
    assert_eq!(ws.get_text("a.h").unwrap(), "a\n");
}

fn ws_of(files: &[(&str, &str)]) -> Workspace {
    Workspace::from_files(
        files
            .iter()
            .map(|(p, c)| ((*p).to_string(), c.as_bytes().to_vec()))
            .collect(),
    )
}

#[test]
fn move_glob_renames_and_fixes_includes() {
    let mut ws = ws_of(&[
        ("k/a_sm90.cu", "a"),
        ("k/b_sm90.cu", "b"),
        (
            "k/all.cu",
            "#include \"a_sm90.cu\"\n#  include \"b_sm90.cu\" // b\n#include <a_sm90.cu>\n",
        ),
        ("k/other.cu", "int x; // \"a_sm90.cu\"\n"),
    ]);
    run_recipe(
        &mut ws,
        "move from=\"k/*_sm90.cu\" to=\"{dir}/{stem}.cuh\" files=2 refs=2\n",
    );
    assert_eq!(
        ws.paths(),
        vec!["k/a_sm90.cuh", "k/all.cu", "k/b_sm90.cuh", "k/other.cu"]
    );
    // Angle-bracket includes and text outside directives are left alone.
    assert_eq!(
        ws.get_text("k/all.cu").unwrap(),
        "#include \"a_sm90.cuh\"\n#  include \"b_sm90.cuh\" // b\n#include <a_sm90.cu>\n"
    );
    assert_eq!(
        ws.get_text("k/other.cu").unwrap(),
        "int x; // \"a_sm90.cu\"\n"
    );
}

#[test]
fn move_fixes_includes_of_a_moved_includer() {
    let mut ws = ws_of(&[
        (
            "csrc/api.cu",
            "#include \"../common/util.h\"\n#include \"local.h\"\n",
        ),
        ("csrc/local.h", ""),
        ("common/util.h", ""),
    ]);
    run_recipe(
        &mut ws,
        "move from=\"csrc/api.cu\" to=\"kernel/src/api.cu\" refs=2\n",
    );
    assert_eq!(
        ws.get_text("kernel/src/api.cu").unwrap(),
        "#include \"../../common/util.h\"\n#include \"../../csrc/local.h\"\n"
    );

    // Moving a directory together keeps its internal includes as they are.
    let mut ws = ws_of(&[
        ("csrc/api.cu", "#include \"local.h\"\n"),
        ("csrc/local.h", ""),
    ]);
    run_recipe(&mut ws, "move from=\"csrc\" to=\"kernel\"\n");
    assert_eq!(
        ws.get_text("kernel/api.cu").unwrap(),
        "#include \"local.h\"\n"
    );
}

#[test]
fn move_include_rewrites_are_pinned() {
    let files = [("k/a.cu", "a"), ("k/all.cu", "#include \"a.cu\"\n")];
    let mut ws = ws_of(&files);
    let err = run_recipe_err(&mut ws, "move from=\"k/a.cu\" to=\"k/a.cuh\"\n");
    assert!(err.contains("pin that with refs=1"), "{err}");

    let mut ws = ws_of(&files);
    let err = run_recipe_err(&mut ws, "move from=\"k/a.cu\" to=\"k/a.cuh\" refs=2\n");
    assert!(err.contains("expected exactly 2 rewritten"), "{err}");
}

#[test]
fn move_glob_is_fully_pinned() {
    let files = [("k/a.cu", "a"), ("k/b.cu", "b"), ("k/b.cuh", "existing")];
    let mut ws = ws_of(&files[..2]);
    let err = run_recipe_err(
        &mut ws,
        "move from=\"k/*.cu\" to=\"{dir}/{stem}.cuh\" files=3\n",
    );
    assert!(err.contains("expected exactly 3 file(s)"), "{err}");

    let mut ws = ws_of(&files);
    let err = run_recipe_err(
        &mut ws,
        "move from=\"k/*.cu\" to=\"{dir}/{stem}.cuh\" files=2\n",
    );
    assert!(err.contains("already exists"), "{err}");
    // Nothing is renamed when any destination clashes.
    assert!(ws.paths().contains(&"k/a.cu".to_string()));

    for bad in [
        "move from=\"k/*.cu\" to=\"k/x.cuh\" files=2\n",
        "move from=\"k/*.cu\" to=\"{dir}/{stem}.cuh\"\n",
        "move from=\"k/a.cu\" to=\"k/a.cuh\" files=1\n",
    ] {
        let parsed = recipe::parse(bad).unwrap();
        assert!(ops::build(&parsed.ops[0], Path::new(".")).is_err(), "{bad}");
    }
}

fn rewrite_one(path: &str, src: &str, recipe: &str) -> String {
    let mut ws = ws_of(&[(path, src)]);
    run_recipe(&mut ws, recipe);
    ws.get_text(path).unwrap().to_string()
}

#[test]
fn rewrite_respects_identifier_boundaries() {
    // Plain replace of `_quant_type` also hit `ft_quant_type`.
    let out = rewrite_one(
        "a.cu",
        "f(_quant_type, ft_quant_type, _quant_type_x);\n",
        "rewrite in=\"a.cu\" pattern=\"_quant_type\" with=\"qt\" changes=1\n",
    );
    assert_eq!(out, "f(qt, ft_quant_type, _quant_type_x);\n");
}

#[test]
fn rewrite_skips_strings_and_comments() {
    // Plain replace of `_cuda` also hit `klist_from_cuda`; text in strings and
    // comments must not match either.
    let src = "import fp4attn_cuda\n# fp4attn_cuda is the extension\nx = \"fp4attn_cuda\"\ny = klist_from_cuda\n";
    let out = rewrite_one(
        "api.py",
        src,
        "rewrite in=\"api.py\" pattern=\"import fp4attn_cuda\" with=\"from . import ops as fp4attn_cuda\" changes=1\n",
    );
    assert_eq!(
        out,
        "from . import ops as fp4attn_cuda\n# fp4attn_cuda is the extension\nx = \"fp4attn_cuda\"\ny = klist_from_cuda\n"
    );
}

#[test]
fn rewrite_holes_cover_balanced_text() {
    let src = "int f() { return 1; }\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n  m.def(\"f\", &f, \"a } brace\");\n  { nested(); }\n}\nint g;\n";
    let out = rewrite_one(
        "a.cu",
        src,
        "rewrite in=\"a.cu\" pattern=\"PYBIND11_MODULE(:[args]) {:[body]}\" with=\"\" changes=1\n",
    );
    assert_eq!(out, "int f() { return 1; }\n\nint g;\n");

    // Nested calls inside a hole, and whitespace that differs from the pattern.
    let out = rewrite_one(
        "t.py",
        "assert numpy.in1d( grad.view(-1), [0, 1] ).all()\n",
        "rewrite in=\"t.py\" pattern=\"numpy.in1d(:[args])\" with=\"numpy.isin(:[args])\" changes=1\n",
    );
    assert_eq!(out, "assert numpy.isin( grad.view(-1), [0, 1] ).all()\n");

    let out = rewrite_one(
        "a.cu",
        "void f(c10::optional<at::Tensor>   &out_, int k);\n",
        "rewrite in=\"a.cu\" pattern=\"c10::optional<:[t]> &:[[name]]\" with=\"std::optional<:[t]> :[name]\" changes=1\n",
    );
    assert_eq!(out, "void f(std::optional<at::Tensor> out_, int k);\n");
}

#[test]
fn rewrite_hole_inside_a_string_stops_at_its_end() {
    let src = "s = parse(\"flash_attn_3::fwd(Tensor q, \"\n    \"Tensor k) -> Tensor\")\nop(\"flash_attn_3::bwd\")\n";
    let out = rewrite_one(
        "t.py",
        src,
        "rewrite in=\"t.py\" pattern=\"\\\"flash_attn_3:::[rest]\\\"\" with=\"add_op_namespace_prefix(\\\"\\\") + \\\":[rest]\\\"\" changes=2\n",
    );
    assert_eq!(
        out,
        "s = parse(add_op_namespace_prefix(\"\") + \"fwd(Tensor q, \"\n    \"Tensor k) -> Tensor\")\nop(add_op_namespace_prefix(\"\") + \"bwd\")\n"
    );
}

#[test]
fn rewrite_is_pinned_and_rejects_vague_patterns() {
    let mut ws = ws_of(&[("a.py", "x = 1\nx = 2\n")]);
    let err = run_recipe_err(
        &mut ws,
        "rewrite in=\"a.py\" pattern=\"x = \" with=\"y = \" changes=1\n",
    );
    assert!(
        err.contains("expected exactly 1 match(es) but found 2"),
        "{err}"
    );
    assert_eq!(ws.get_text("a.py").unwrap(), "x = 1\nx = 2\n");

    for bad in [
        // The pin is mandatory.
        "rewrite in=\"a.py\" pattern=\"x\" with=\"y\"\n",
        // Patterns must be anchored by text.
        "rewrite in=\"a.py\" pattern=\":[a]\" with=\"y\" changes=1\n",
        "rewrite in=\"a.py\" pattern=\":[a] = 1\" with=\"y\" changes=1\n",
        "rewrite in=\"a.py\" pattern=\"f(:[a]:[b])\" with=\"y\" changes=1\n",
        // `with` can only use holes the pattern binds.
        "rewrite in=\"a.py\" pattern=\"f(:[a])\" with=\":[b]\" changes=1\n",
    ] {
        let parsed = recipe::parse(bad).unwrap();
        assert!(ops::build(&parsed.ops[0], Path::new(".")).is_err(), "{bad}");
    }
}

#[test]
fn rewrite_whitespace_matches_inside_comments() {
    let out = rewrite_one(
        "i.py",
        "    import ext._C # Registers operators with PyTorch\n",
        "rewrite in=\"i.py\" pattern=\"import ext._C # Registers operators with PyTorch\" with=\"pass\" changes=1\n",
    );
    assert_eq!(out, "    pass\n");
}

#[test]
fn rewrite_identifier_hole_can_be_continued_by_text() {
    let out = rewrite_one(
        "api.py",
        "import fp4attn_cuda\nimport fp4quant_cuda\nimport torch\n",
        "rewrite in=\"api.py\" pattern=\"import :[[stem]]_cuda\" with=\"from . import ops as :[stem]_cuda\" changes=2\n",
    );
    assert_eq!(
        out,
        "from . import ops as fp4attn_cuda\nfrom . import ops as fp4quant_cuda\nimport torch\n"
    );
}

#[test]
fn extension_converts_a_pybind_module() {
    // The shape of SageAttention3: pybind modules used as objects from Python.
    let mut ws = ws_of(&[
        (
            "k/api.cu",
            "#include <torch/python.h>\n#include <ATen/ATen.h>\n\nvoid fwd();\n\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n    m.def(\"fwd\", &fwd, \"Forward\");\n}\n",
        ),
        (
            "torch-ext/pkg/api.py",
            "\"\"\"Doc.\"\"\"\nimport torch\nimport attn_cuda\n\n\ndef f(x):\n    # attn_cuda is the extension\n    return attn_cuda.fwd(x)\n",
        ),
    ]);
    run_recipe(
        &mut ws,
        "extension sources=\"k/*.cu\" modules=\"attn_cuda\" changes=3\n",
    );
    assert_eq!(
        ws.get_text("k/api.cu").unwrap(),
        "#include <torch/all.h>\n#include <ATen/ATen.h>\n\nvoid fwd();\n"
    );
    assert_eq!(
        ws.get_text("torch-ext/pkg/api.py").unwrap(),
        "\"\"\"Doc.\"\"\"\nimport torch\nfrom ._ops import ops as attn_cuda\n\n\ndef f(x):\n    # attn_cuda is the extension\n    return attn_cuda.fwd(x)\n"
    );
}

#[test]
fn extension_namespaces_torch_library_ops() {
    // The shape of Flash Attention 3: TORCH_LIBRARY with a fixed namespace,
    // loaded for its side effect and called through torch.ops.
    let mut ws = ws_of(&[
        (
            "csrc/api.cpp",
            "void f();\n\nSTABLE_TORCH_LIBRARY(fa3, m) {\n    m.def(\"fwd(Tensor q) -> Tensor\");\n}\n\nSTABLE_TORCH_LIBRARY_IMPL(fa3, CUDA, m) {\n    m.impl(\"fwd\", &f);\n}\n",
        ),
        (
            "torch-ext/fa/sub/iface.py",
            "import os\nfrom typing import (\n    Optional,\n)\n\nimport fa3._C # Registers operators with PyTorch\n\ngpu = torch.ops.fa3\n\n@torch.library.custom_op(\"fa3::_fwd\", mutates_args=())\ndef _fwd(q):\n    warn(\"fa3::_fwd (from fa3._C) not found\")\n",
        ),
    ]);
    run_recipe(
        &mut ws,
        "extension sources=\"csrc/*.cpp\" namespace=\"fa3\" modules=\"fa3._C\" changes=5\n",
    );
    assert_eq!(
        ws.get_text("csrc/api.cpp").unwrap(),
        "void f();\n\n#include \"../torch-ext/registration.h\"\n\nSTABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {\n    m.def(\"fwd(Tensor q) -> Tensor\");\n}\n\nSTABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {\n    m.impl(\"fwd\", &f);\n}\n"
    );
    // Strings that merely mention the namespace are left alone.
    assert_eq!(
        ws.get_text("torch-ext/fa/sub/iface.py").unwrap(),
        "import os\nfrom typing import (\n    Optional,\n)\n\nfrom .. import _ops # Registers operators with PyTorch\nfrom .._ops import add_op_namespace_prefix, ops\n\ngpu = ops\n\n@torch.library.custom_op(add_op_namespace_prefix(\"_fwd\"), mutates_args=())\ndef _fwd(q):\n    warn(\"fa3::_fwd (from fa3._C) not found\")\n"
    );
}

#[test]
fn extension_redirects_package_relative_imports() {
    // The shape of torch-ms-deform-attn: a setuptools extension built inside
    // the package and imported relatively, once for its side effect and once
    // as an object.
    let mut ws = ws_of(&[
        (
            "torch-ext/msda/_registrations.py",
            "import torch\n\nfrom . import _C  # noqa: F401 - loads registrations\n\nforward = _native_op(\"msda::forward\")\n",
        ),
        (
            "torch-ext/msda/sub/api.py",
            "from typing import Optional\nfrom .. import _C\n\n\ndef f(x):\n    return _C.fwd(x)\n",
        ),
    ]);
    run_recipe(
        &mut ws,
        "extension namespace=\"msda\" modules=\"_C\" changes=3\n",
    );
    assert_eq!(
        ws.get_text("torch-ext/msda/_registrations.py").unwrap(),
        "import torch\n\nfrom . import _ops  # noqa: F401 - loads registrations\nfrom ._ops import add_op_namespace_prefix\n\nforward = _native_op(add_op_namespace_prefix(\"forward\"))\n"
    );
    assert_eq!(
        ws.get_text("torch-ext/msda/sub/api.py").unwrap(),
        "from typing import Optional\nfrom .._ops import ops as _C\n\n\ndef f(x):\n    return _C.fwd(x)\n"
    );
}

#[test]
fn extension_refuses_what_it_cannot_convert() {
    let mut ws = ws_of(&[(
        "k/a.cu",
        "py::dict f();\nPYBIND11_MODULE(X, m) {\n  m.def(\"f\", &f);\n}\n",
    )]);
    let err = run_recipe_err(&mut ws, "extension sources=\"k/*.cu\" changes=1\n");
    assert!(err.contains("still uses pybind11"), "{err}");

    let mut ws = ws_of(&[("torch-ext/p/a.py", "from attn_cuda import fwd\n")]);
    let err = run_recipe_err(&mut ws, "extension modules=\"attn_cuda\" changes=0\n");
    assert!(err.contains("is not supported"), "{err}");

    let mut ws = ws_of(&[("k/a.cu", "PYBIND11_MODULE(X, m) {\n}\n")]);
    let err = run_recipe_err(&mut ws, "extension sources=\"k/*.cu\" changes=2\n");
    assert!(
        err.contains("expected exactly 2 change(s) but made 1 (1 pybind module(s) removed)"),
        "{err}"
    );
}

#[test]
fn extension_side_effect_import_ignores_unrelated_names() {
    // Another package's module that happens to share the extension's name is
    // not a use of the extension.
    let mut ws = ws_of(&[(
        "torch-ext/fa/iface.py",
        "try:\n    import fa3._C\nexcept ImportError:\n    from aiter.ops import fa3 as gpu\n",
    )]);
    run_recipe(&mut ws, "extension modules=\"fa3._C\" changes=1\n");
    assert_eq!(
        ws.get_text("torch-ext/fa/iface.py").unwrap(),
        "try:\n    from . import _ops\nexcept ImportError:\n    from aiter.ops import fa3 as gpu\n"
    );
}

#[test]
fn extension_replaces_a_jit_build() {
    // The shape of MSA's helpers: torch.utils.cpp_extension.load at import time.
    let src = concat!(
        "\"\"\"JIT-loaded extension.\"\"\"\n",
        "\n",
        "from __future__ import annotations\n",
        "\n",
        "import os\n",
        "\n",
        "import torch\n",
        "from torch.utils.cpp_extension import load\n",
        "\n",
        "_THIS_DIR = os.path.dirname(os.path.abspath(__file__))\n",
        "_SRC = os.path.join(_THIS_DIR, \"k.cu\")\n",
        "\n",
        "_extra_cflags = [\"-O3\"]\n",
        "_extra_cuda_cflags = [\n",
        "    \"-O3\",\n",
        "    \"-arch=sm_100\",\n",
        "]\n",
        "\n",
        "_ext = load(\n",
        "    name=\"k_ext\",\n",
        "    sources=[_SRC],\n",
        "    extra_cflags=_extra_cflags,\n",
        "    extra_cuda_cflags=_extra_cuda_cflags,\n",
        ")\n",
        "\n",
        "_UNRELATED = 1\n",
        "\n",
        "\n",
        "def run(x: torch.Tensor) -> None:\n",
        "    _ext.run(x)\n",
    );
    let mut ws = ws_of(&[("torch-ext/pkg/sub/k/__init__.py", src)]);
    run_recipe(&mut ws, "extension modules=\"k_ext\" changes=7\n");
    assert_eq!(
        ws.get_text("torch-ext/pkg/sub/k/__init__.py").unwrap(),
        concat!(
            "\"\"\"JIT-loaded extension.\"\"\"\n",
            "\n",
            "from __future__ import annotations\n",
            "\n",
            "import torch\n",
            "\n",
            "from ..._ops import ops as _ext\n",
            "\n",
            "_UNRELATED = 1\n",
            "\n",
            "\n",
            "def run(x: torch.Tensor) -> None:\n",
            "    _ext.run(x)\n",
        )
    );

    // A setting still used elsewhere is kept, and so is what it uses.
    let src = "import os\nfrom torch.utils import cpp_extension\n\nD = os.path.dirname(__file__)\n_ext = cpp_extension.load(\"k_ext\", sources=[os.path.join(D, \"k.cu\")])\nprint(D)\n";
    let mut ws = ws_of(&[("torch-ext/pkg/k.py", src)]);
    run_recipe(&mut ws, "extension modules=\"k_ext\" changes=2\n");
    assert_eq!(
        ws.get_text("torch-ext/pkg/k.py").unwrap(),
        "import os\n\nD = os.path.dirname(__file__)\nfrom ._ops import ops as _ext\nprint(D)\n"
    );
}

#[test]
fn kernel_and_torch_src_follow_includes() {
    let mut ws = ws_of(&[
        // Quoted: next to the includer first, then the include directories.
        (
            "k/inst/a.cu",
            "#include \"launch.h\"\n#include \"local.h\"\n#include <cutlass/cutlass.h>\n",
        ),
        ("k/inst/local.h", "#pragma once\n"),
        (
            "k/launch.h",
            "#include <util/shared.h>\n#include \"../common.h\"\n",
        ),
        ("k/unused.h", ""),
        ("common.h", ""),
        // Angle brackets: only the include directories.
        ("util/shared.h", "#  include \"deep.hpp\"\n"),
        ("util/deep.hpp", ""),
        ("torch-ext/binding.cpp", "#include \"../k/launch.h\"\n"),
    ]);
    run_recipe(
        &mut ws,
        concat!(
            "kernel name=\"k\" backend=\"cuda\" src=\"k/inst/*.cu\" include=\"k,.\" follow_includes=#true\n",
            "manifest name=\"k\" backends=\"cuda\" torch_src=\"torch-ext/*.cpp\" torch_include=\".\" torch_follow_includes=#true\n",
        ),
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(
        toml.contains(concat!(
            "src = [\n",
            "    \"common.h\",\n",
            "    \"k/inst/a.cu\",\n",
            "    \"k/inst/local.h\",\n",
            "    \"k/launch.h\",\n",
            "    \"util/deep.hpp\",\n",
            "    \"util/shared.h\",\n",
            "]"
        )),
        "{toml}"
    );
    assert!(
        toml.contains(concat!(
            "src = [\n",
            "    \"common.h\",\n",
            "    \"k/launch.h\",\n",
            "    \"torch-ext/binding.cpp\",\n",
            "    \"util/deep.hpp\",\n",
            "    \"util/shared.h\",\n",
            "]"
        )),
        "{toml}"
    );
    assert!(!toml.contains("unused.h"), "{toml}");
}

#[test]
fn verify_rejects_unresolved_relative_imports() {
    let ok = [
        (
            "torch-ext/pkg/__init__.py",
            "from ._ops import ops\nfrom .sub import a\nfrom . import sub\n",
        ),
        (
            "torch-ext/pkg/sub/__init__.py",
            "from ..vend.copy import f\nfrom .. import vend\n",
        ),
        ("torch-ext/pkg/vend/copy.py", "from . import copy\n"),
        ("tests/test_a.py", "from .helpers import h\n"),
        ("tests/helpers.py", ""),
    ];
    let pipeline = |ws: &mut Workspace| {
        let parsed = recipe::parse("expect in=\"**\" files=5\n").unwrap();
        crate::run_pipeline_with(
            ws,
            &parsed.ops,
            Path::new("."),
            Path::new("."),
            BTreeMap::new(),
            &mut |_, _| {},
        )
        .map(|_| ())
    };
    let mut ws = ws_of(&ok);
    pipeline(&mut ws).unwrap();

    // A pruned module and a namespace package without the named submodule.
    let mut files = ok.to_vec();
    files[2] = (
        "torch-ext/pkg/vend/copy.py",
        "from ..vend.utils import g\nfrom . import rounding\n",
    );
    let mut ws = ws_of(&files);
    let err = format!("{:#}", pipeline(&mut ws).unwrap_err());
    assert!(
        err.contains("torch-ext/pkg/vend/copy.py: from ..vend.utils import g"),
        "{err}"
    );
    assert!(
        err.contains("torch-ext/pkg/vend/copy.py: from . import rounding"),
        "{err}"
    );
    assert!(!err.contains("_ops"), "{err}");
}

#[test]
fn verify_accepts_compiled_extension_modules() {
    let pipeline = |ws: &mut Workspace, files: usize| {
        let parsed = recipe::parse(&format!("expect in=\"**\" files={files}\n")).unwrap();
        crate::run_pipeline_with(
            ws,
            &parsed.ops,
            Path::new("."),
            Path::new("."),
            BTreeMap::new(),
            &mut |_, _| {},
        )
        .map(|_| ())
    };
    let ok = [
        (
            "pkg/__init__.py",
            concat!(
                "from ._plain import a\n",
                "from ._tagged import b\n",
                "from ._abi3 import c\n",
                "from .libs import _inner\n",
                "from .libs._inner import d\n",
            ),
        ),
        ("pkg/_plain.so", ""),
        ("pkg/_tagged.cpython-312-x86_64-linux-gnu.so", ""),
        ("pkg/_abi3.abi3.so", ""),
        ("pkg/libs/_inner.pyd", ""),
    ];
    let mut ws = ws_of(&ok);
    pipeline(&mut ws, 5).unwrap();

    // Submodules and names of an extension are defined by the library, also
    // when stubs for it sit in a directory next to it.
    let nested = [
        (
            "pkg/__init__.py",
            concat!(
                "from ._core import ir\n",
                "from ._core.ir import Value\n",
                "from ._core.sub.deeper import thing\n",
            ),
        ),
        ("pkg/_core.abi3.so", ""),
        ("pkg/_core/ir.pyi", ""),
    ];
    let mut ws = ws_of(&nested);
    pipeline(&mut ws, 3).unwrap();

    // Files that merely start with the module name are not extension modules.
    let bad = [
        (
            "pkg/__init__.py",
            "from ._ext import a\nfrom ._other import b\n",
        ),
        ("pkg/_ext.so.txt", ""),
        ("pkg/_other_so", ""),
    ];
    let mut ws = ws_of(&bad);
    let err = format!("{:#}", pipeline(&mut ws, 3).unwrap_err());
    assert!(err.contains("from ._ext import a"), "{err}");
    assert!(err.contains("from ._other import b"), "{err}");
}

#[test]
fn verify_checks_declared_signatures() {
    let upstream = "#include <x>\nstd::tuple<at::Tensor, at::Tensor>\nmha_fwd(at::Tensor q,   // (b, s, h, d)\n        // TODO\n        std::optional<const at::Tensor> &sinks_ // (h)\n        ) {\n    run_mha_fwd(params);\n    auto r = mha_fwd(q, sinks);\n    return mha_fwd(q, sinks);\n}\n";
    // Names and defaults may differ between a declaration and its definition.
    let decl = "#pragma once\nstd::tuple<at::Tensor, at::Tensor> mha_fwd(\n    at::Tensor query,\n    std::optional<const at::Tensor>& sinks = std::nullopt);\n";
    let pipeline = |ws: &mut Workspace| {
        let parsed = recipe::parse("expect in=\"**\" files=2\n").unwrap();
        crate::run_pipeline_with(
            ws,
            &parsed.ops,
            Path::new("."),
            Path::new("."),
            BTreeMap::new(),
            &mut |_, _| {},
        )
        .map(|_| ())
    };
    let mut ws = ws_of(&[("csrc/api.cpp", upstream), ("torch-ext/b.h", decl)]);
    pipeline(&mut ws).unwrap();

    let changed = upstream.replace(
        "&sinks_ // (h)\n",
        "&sinks_, // (h)\n        bool only_qv\n",
    );
    let mut ws = ws_of(&[("csrc/api.cpp", changed.as_str()), ("torch-ext/b.h", decl)]);
    let err = format!("{:#}", pipeline(&mut ws).unwrap_err());
    assert!(
        err.contains("torch-ext/b.h: mha_fwd(at::Tensor query,std::optional<const at::Tensor>&sinks=std::nullopt)")
            && err.contains(
                "defined in csrc/api.cpp: mha_fwd(at::Tensor q,std::optional<const at::Tensor>&sinks_,bool only_qv)"
            )
            && err.contains("parameter 3: declared nothing, defined `bool`"),
        "{err}"
    );

    // A declaration nothing in the port defines.
    let mut ws = ws_of(&[
        ("csrc/api.cpp", "int other() { return 0; }\n"),
        ("torch-ext/b.h", decl),
    ]);
    let err = format!("{:#}", pipeline(&mut ws).unwrap_err());
    assert!(err.contains("has no definition in the port"), "{err}");

    // An overload set passes when one definition matches.
    let overloads = format!("{upstream}void mha_fwd(int x) {{}}\n");
    let mut ws = ws_of(&[
        ("csrc/api.cpp", overloads.as_str()),
        ("torch-ext/b.h", decl),
    ]);
    pipeline(&mut ws).unwrap();
}

#[test]
fn signature_types_drop_names_and_defaults() {
    let sig = |params: &str| crate::rewrite::Signature {
        name: "f".into(),
        params: params.into(),
        definition: false,
    };
    assert_eq!(
        sig(
            "torch::Tensor const&w,bool is_int4,int64_t n=3,std::map<int, int>m,unsigned int,float"
        )
        .types(),
        [
            "torch::Tensor const&",
            "bool",
            "int64_t",
            "std::map<int, int>",
            "unsigned int",
            "float"
        ]
    );
}

#[test]
fn expect_blob_pins_an_upstream_file() {
    // `printf 'hello\n' | git hash-object --stdin`
    let id = "ce013625030ba8dba906f756967f9e9ca394464a";
    assert_eq!(crate::ops::expect::git_blob_id(b"hello\n"), id);
    let recipe = format!("expect in=\"csrc/*.cu\" blob=\"{id}\"\n");
    let mut ws = ws_of(&[("csrc/a.cu", "hello\n")]);
    run_recipe(&mut ws, &recipe);

    let mut ws = ws_of(&[("csrc/a.cu", "hello!\n")]);
    let err = run_recipe_err(&mut ws, &recipe);
    assert!(
        err.contains("csrc/a.cu is no longer the upstream file")
            && err.contains(&format!("`git diff {id} ")),
        "{err}"
    );

    let mut ws = ws_of(&[("csrc/a.cu", "hello\n"), ("csrc/b.cu", "hello\n")]);
    let err = run_recipe_err(&mut ws, &recipe);
    assert!(err.contains("match exactly one file, found 2"), "{err}");
}

#[test]
fn manifest_source_field() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" version=1 edition=6 license=\"MIT\" upstream=\"https://github.com/o/k.git\" source=\"https://github.com/h/c/tree/main/k\" backends=\"rocm\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains(concat!(
        "upstream = \"https://github.com/o/k.git\"\n",
        "source = \"https://github.com/h/c/tree/main/k\"\n",
        "backends = [\"rocm\"]\n",
    )));
}

#[test]
fn manifest_kernel_depends_pins_revisions_and_versions() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"rocm\" kernel_depends=\"kernels-staging/flydsl@pr-1323,kernels-community/einops=1\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains(concat!(
        "kernel-depends = [\n",
        "    { repo-id = \"kernels-staging/flydsl\", revision = \"pr-1323\" },\n",
        "    { repo-id = \"kernels-community/einops\", version = 1 },\n",
        "]\n",
    )));
}

#[test]
fn manifest_kernel_depends_precedes_general_subtables() {
    // `kernel-depends` is a key of `[general]`, so TOML requires it to come before
    // the `[general.*]` tables.
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"rocm\" kernel_depends=\"a/b=1\" repo_id=\"x/k\" noarch=#true\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.find("kernel-depends").unwrap() < toml.find("[general.hub]").unwrap());
}

#[test]
fn manifest_noarch_rocm_archs() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    run_recipe(
        &mut ws,
        "manifest name=\"k\" backends=\"rocm\" noarch=#true rocm_archs=\"gfx942,gfx1201\"\n",
    );
    let toml = ws.get_text("build.toml").unwrap();
    assert!(toml.contains("[torch-noarch]\nrocm_archs = [\"gfx942\", \"gfx1201\"]\n"));
}

#[test]
fn manifest_kernel_depends_rejects_malformed_entries() {
    for (entry, message) in [
        ("flydsl@pr-1", "must be org/name"),
        ("a/b", "must be org/name=VERSION or org/name@REVISION"),
        ("a/b=x", "version must be an integer"),
        ("a/b@", "empty revision"),
        ("a/b/c=1", "must be org/name"),
    ] {
        let recipe = format!(
            "manifest name=\"k\" backends=\"rocm\" kernel_depends=\"{entry}\" noarch=#true\n"
        );
        let mut ws = Workspace::from_files(BTreeMap::new());
        let err = run_recipe_err(&mut ws, &recipe);
        assert!(err.contains(message), "{entry}: {err}");
    }
}

#[test]
fn manifest_rocm_archs_only_applies_to_noarch() {
    let mut ws = Workspace::from_files(BTreeMap::new());
    let err = run_recipe_err(
        &mut ws,
        "manifest name=\"k\" backends=\"rocm\" torch_src=\"*.cpp\" rocm_archs=\"gfx1201\"\n",
    );
    assert!(err.contains("rocm_archs applies to noarch=true"), "{err}");
}

fn kernelize_dependency(src: &str) -> String {
    python::kernelize_imports_from(
        "torch-ext/pkg/mod.py",
        src,
        "flydsl",
        "flydsl",
        &python::KernelSource::Dependency {
            kernel: "kernels-staging/flydsl",
        },
    )
    .unwrap()
    .unwrap()
    .0
}

#[test]
fn kernelize_imports_dependency_resolves_through_get_kernel_dep() {
    let src = concat!(
        "import torch\n",
        "import flydsl.expr as fx\n",
        "from flydsl._mlir.dialects import fly, llvm\n",
        "from flydsl.expr import const_expr as ce\n",
        "from flydsl import autotune\n",
        "\n",
        "def f():\n",
        "    from flydsl.runtime.device import is_rdna_arch\n",
        "    return is_rdna_arch\n",
    );
    let out = kernelize_dependency(src);
    assert_eq!(
        out,
        concat!(
            "import torch\n",
            "import kernels\n",
            "flydsl = kernels.get_kernel_dep(\"kernels-staging/flydsl\")\n",
            "fx = flydsl.expr\n",
            "fly = flydsl._mlir.dialects.fly\n",
            "llvm = flydsl._mlir.dialects.llvm\n",
            "ce = flydsl.expr.const_expr\n",
            "autotune = flydsl.autotune\n",
            "\n",
            "def f():\n",
            "    is_rdna_arch = flydsl.runtime.device.is_rdna_arch\n",
            "    return is_rdna_arch\n",
        )
    );
    let remaining = python::absolute_self_imports("torch-ext/pkg/mod.py", &out, "flydsl").unwrap();
    assert_eq!(remaining.len(), 0, "{remaining:?}");
}

#[test]
fn kernelize_imports_dependency_recipe_does_not_take_a_version() {
    let files = || {
        Workspace::from_files(BTreeMap::from([(
            "a.py".into(),
            b"import flydsl.expr as fx\n".to_vec(),
        )]))
    };
    let ok = "kernelize_imports in=\"**/*.py\" package=\"flydsl\" kernel=\"kernels-staging/flydsl\" dependency=#true";
    let mut ws = files();
    run_recipe(&mut ws, ok);
    assert!(
        ws.get_text("a.py")
            .unwrap()
            .contains("kernels.get_kernel_dep(\"kernels-staging/flydsl\")")
    );
    let err = run_recipe_err(&mut files(), &format!("{ok} version=1"));
    assert!(err.contains("cannot be combined with dependency"), "{err}");
}

#[test]
fn signatures_ignore_statements_in_bodies() {
    let text = "#define CHECK(c) do { if (!(c)) throw E(\"Assertion\", __FILE__, #c); } while (0)\n\
                namespace ns {\n\
                int entry(at::Tensor q);\n\
                extern \"C\" { void c_entry(int x); }\n\
                struct S { int get_n() const { return n; } };\n\
                void h(T *self) {\n\
                    // flattened\n\
                    ASSERT(x % 2 == 0);\n\
                #endif\n\
                    __syncwarp();\n\
                    const Gin gin(comm, w, 0, MODE);\n\
                    c10::List<c10::IValue> contexts(c10::AnyType::get());\n\
                    return self->buf->all_gather(a, b);\n\
                }\n\
                }\n";
    let sigs = crate::rewrite::function_signatures(text);
    let decls: Vec<_> = sigs
        .iter()
        .filter(|s| !s.definition)
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(decls, ["entry", "c_entry"], "{decls:?}");
}
