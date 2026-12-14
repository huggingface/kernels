use std::io::Write;
use std::path::PathBuf;

use eyre::{bail, Context, Result};
use itertools::Itertools;
use kernels_common::config::{Backend, Build, General, Torch};
use minijinja::context;

use crate::pyproject::common::{
    prefix_and_join_includes, write_add_build_metadata_py, write_cmake_file, write_metadata,
};
use crate::pyproject::ops_identifier::KernelIdentifier;
use crate::pyproject::FileSet;

use crate::pyproject::deps::render_deps;

use crate::pyproject::kernel::render_kernel_components;

mod noarch;
pub use noarch::write_torch_ext_noarch;

static BUILD_VARIANTS_UTILS: &str = include_str!("../templates/torch/build-variants.cmake");
static CMAKE_KERNEL: &str = include_str!("../templates/kernel.cmake");
static CMAKE_UTILS: &str = include_str!("../templates/utils.cmake");
static COMPILE_METAL_CMAKE: &str = include_str!("../templates/torch/metal/compile-metal.cmake");
static GET_GPU_LANG: &str = include_str!("../templates/torch/get_gpu_lang.cmake");
static GET_GPU_LANG_PY: &str = include_str!("../templates/torch/get_gpu_lang.py");
static HIPIFY: &str = include_str!("../templates/torch/cuda/hipify.py");
static METALLIB_TO_HEADER_PY: &str = include_str!("../templates/torch/metal/metallib_to_header.py");
static REGISTRATION_H: &str = include_str!("../templates/torch/registration.h");
static OPS_PY_IN: &str = include_str!("../templates/torch/_ops.py.in");

fn write_setup_py(
    env: &minijinja::Environment,
    general: &General,
    torch: &Torch,
    kernel_id: &KernelIdentifier,
    file_set: &mut FileSet,
) -> Result<()> {
    let writer = file_set.entry("setup.py");

    let data_globs = torch
        .data_extensions()
        .map(|exts| exts.iter().map(|ext| format!("\"**/*.{ext}\"")).join(", "));

    env.get_template("torch/setup.py")
        .wrap_err("Cannot get setup.py template")?
        .render_captured_to(
            context! {
                data_globs => data_globs,
                kernel_name => kernel_id.name(),
                kernel_unique_id => kernel_id.unique_id(),
                python_name => general.name.python_name(),
                version => "0.1.0",
            },
            writer,
        )
        .wrap_err("Cannot render setup.py template")?;

    Ok(())
}

fn write_pyproject_toml(
    env: &minijinja::Environment,
    general: &General,
    file_set: &mut FileSet,
) -> Result<()> {
    let writer = file_set.entry("pyproject.toml");

    // Common python dependencies (no backend-specific ones)
    let python_dependencies =
        itertools::process_results(general.general_python_depends(), |iter| {
            iter.flat_map(|(_, deps)| deps.python.iter().map(|d| format!("\"{}\"", d.pkg)))
                .join(", ")
        })?;

    // Collect backend-specific dependencies for all backends
    let mut backend_dependencies = Vec::new();
    for backend in &Backend::all() {
        let deps = itertools::process_results(general.backend_python_depends(*backend), |iter| {
            iter.flat_map(|(_, deps)| deps.python.iter().map(|d| format!("\"{}\"", d.pkg)))
                .join(", ")
        })?;

        if !deps.is_empty() {
            backend_dependencies.push((backend.to_string(), deps));
        }
    }

    env.get_template("torch/pyproject.toml")
        .wrap_err("Cannot get pyproject.toml template")?
        .render_captured_to(
            context! {
                python_name => general.name.python_name(),
                python_dependencies => python_dependencies,
                backend_dependencies => backend_dependencies,
            },
            writer,
        )
        .wrap_err("Cannot render kernel template")?;

    Ok(())
}

fn write_torch_registration_macros(file_set: &mut FileSet) -> Result<()> {
    let mut path = PathBuf::new();
    path.push("torch-ext");
    path.push("registration.h");
    file_set
        .entry(path)
        .extend_from_slice(REGISTRATION_H.as_bytes());

    Ok(())
}

fn render_binding(
    env: &minijinja::Environment,
    torch: &Torch,
    name: &str,
    write: &mut impl Write,
) -> Result<()> {
    env.get_template("torch/torch-binding.cmake")
        .wrap_err("Cannot get Torch binding template")?
        .render_captured_to(
            context! {
                includes => torch.include.as_ref().map(prefix_and_join_includes),
                name => name,
                src => torch.src,
                cxx_flags => torch.cxx_flags.as_deref().map(|flags| flags.join(";")),
            },
            &mut *write,
        )
        .wrap_err("Cannot render Torch binding template")?;

    write.write_all(b"\n")?;

    Ok(())
}

/// Writes all CMake helper files that any backend might need.
/// Each backend will use only the files it references in its CMakeLists.txt.
fn write_cmake_helpers(file_set: &mut FileSet) {
    write_cmake_file(file_set, "utils.cmake", CMAKE_UTILS.as_bytes());
    write_cmake_file(file_set, "kernel.cmake", CMAKE_KERNEL.as_bytes());
    write_cmake_file(
        file_set,
        "build-variants.cmake",
        BUILD_VARIANTS_UTILS.as_bytes(),
    );
    write_add_build_metadata_py(file_set);
    write_cmake_file(file_set, "hipify.py", HIPIFY.as_bytes());
    write_cmake_file(
        file_set,
        "compile-metal.cmake",
        COMPILE_METAL_CMAKE.as_bytes(),
    );
    write_cmake_file(
        file_set,
        "metallib_to_header.py",
        METALLIB_TO_HEADER_PY.as_bytes(),
    );
    write_cmake_file(file_set, "get_gpu_lang.cmake", GET_GPU_LANG.as_bytes());
    write_cmake_file(file_set, "get_gpu_lang.py", GET_GPU_LANG_PY.as_bytes());
    write_cmake_file(file_set, "_ops.py.in", OPS_PY_IN.as_bytes());
}

fn render_extension(
    env: &minijinja::Environment,
    general: &General,
    torch: &Torch,
    write: &mut impl Write,
) -> Result<()> {
    env.get_template("torch/torch-extension.cmake")
        .wrap_err("Cannot get Torch extension template")?
        .render_captured_to(
            context! {
                python_name => general.name.python_name(),
                data_extensions => torch.data_extensions(),
            },
            &mut *write,
        )
        .wrap_err("Cannot render Torch extension template")?;

    write.write_all(b"\n")?;

    Ok(())
}

#[derive(serde::Serialize)]
struct StableAbiBackend {
    backend: String,
    version: String,
}

fn render_preamble(
    env: &minijinja::Environment,
    general: &General,
    torch: &Torch,
    kernel_id: &KernelIdentifier,
    write: &mut impl Write,
) -> Result<()> {
    let cuda_minver = general.cuda.as_ref().and_then(|c| c.minver.as_ref());
    let cuda_maxver = general.cuda.as_ref().and_then(|c| c.maxver.as_ref());
    let xpu_torch_minver = general.xpu.as_ref().and_then(|x| x.torch_minver.as_ref());

    // The backend is detected at CMake configure time, so render the stable ABI
    // version (if any) for each backend and let CMake select the right one.
    let stable_abi: Vec<StableAbiBackend> = general
        .backends
        .iter()
        .filter_map(|backend| {
            torch
                .stable_abi
                .as_ref()
                .and_then(|abi| abi.for_backend(*backend))
                .map(|version| StableAbiBackend {
                    backend: backend.as_str().to_string(),
                    version: version.to_string(),
                })
        })
        .collect();

    env.get_template("torch/preamble.cmake")
        .wrap_err("Cannot get CMake prelude template")?
        .render_captured_to(
            context! {
                kernel_name => kernel_id.name(),
                kernel_unique_id => kernel_id.unique_id(),
                python_name => general.name.python_name(),
                cuda_minver => cuda_minver.map(|v| v.to_string()),
                cuda_maxver => cuda_maxver.map(|v| v.to_string()),
                torch_minver => torch.minver.as_ref().map(|v| v.to_string()),
                torch_maxver => torch.maxver.as_ref().map(|v| v.to_string()),
                xpu_torch_minver => xpu_torch_minver.map(|v| v.to_string()),
                stable_abi => stable_abi,
            },
            &mut *write,
        )
        .wrap_err("Cannot render CMake prelude template")?;

    write.write_all(b"\n")?;

    Ok(())
}

fn write_cmake(
    env: &minijinja::Environment,
    build: &Build,
    torch: &Torch,
    name: &str,
    kernel_id: &KernelIdentifier,
    file_set: &mut FileSet,
) -> Result<()> {
    write_cmake_helpers(file_set);

    let cmake_writer = file_set.entry("CMakeLists.txt");

    render_preamble(env, &build.general, torch, kernel_id, cmake_writer)?;

    render_deps(env, build, cmake_writer)?;

    render_binding(env, torch, name, cmake_writer)?;

    render_kernel_components(env, build, cmake_writer)?;

    render_extension(env, &build.general, torch, cmake_writer)?;

    Ok(())
}

pub fn write_torch_ext(
    env: &minijinja::Environment,
    build: &Build,
    kernel_id: &KernelIdentifier,
) -> Result<FileSet> {
    let torch_ext = match build.framework.torch() {
        Some(torch_ext) => torch_ext,
        None => bail!("Build configuration does not have `torch` section"),
    };

    let mut file_set = FileSet::default();

    write_cmake(
        env,
        build,
        torch_ext,
        build.general.name.as_str(),
        kernel_id,
        &mut file_set,
    )?;

    write_setup_py(env, &build.general, torch_ext, kernel_id, &mut file_set)?;

    write_pyproject_toml(env, &build.general, &mut file_set)?;

    write_torch_registration_macros(&mut file_set)?;

    write_metadata(build, kernel_id, &mut file_set)?;

    Ok(file_set)
}
