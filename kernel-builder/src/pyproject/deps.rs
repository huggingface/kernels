use std::collections::HashSet;
use std::io::Write;

use eyre::{bail, Context, Result};
use minijinja::{context, Environment};

use kernels_common::config::{Build, Dependency};

pub fn render_deps(env: &Environment, build: &Build, write: &mut impl Write) -> Result<()> {
    // Collect all dependencies.
    let mut deps = HashSet::new();
    for kernel in build.kernels.values() {
        deps.extend(kernel.depends())
    }

    // Only the sycl-tla setup composes the AOT options, do not drop the
    // GRF size silently.
    let cri_grf_size = build.general.xpu.as_ref().and_then(|xpu| xpu.cri_grf_size);
    if cri_grf_size.is_some() && !deps.contains(&Dependency::SyclTla) {
        bail!("`general.xpu.cri-grf-size` needs a kernel that depends on `sycl-tla`");
    }

    for dep in deps {
        match dep {
            Dependency::Cutlass2_10 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "2.10.0",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass3_5 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "3.5.1",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass3_6 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "3.6.0",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass3_8 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "3.8.0",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass3_9 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "3.9.2",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass4_0 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "4.0.0",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::Cutlass4_5 => {
                env.get_template("cuda/dep-cutlass.cmake")
                    .wrap_err("Cannot get CUTLASS dependency template")?
                    .render_captured_to(
                        context! {
                            version => "4.5.2",
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render CUTLASS dependency template")?;
            }
            Dependency::SyclTla => {
                // The GRF size is an ocloc option for the whole image, which
                // only holds cri code (other GPUs JIT from its SPIR-V).
                let sycl_aot_internal_options = match cri_grf_size {
                    None => None,
                    Some(size) if !matches!(size, 128 | 256 | 512) => {
                        bail!("`general.xpu.cri-grf-size` must be 128, 256, or 512, got {size}")
                    }
                    Some(size) => Some(format!("-cl-intel-{size}-GRF-per-thread")),
                };
                env.get_template("xpu/dep-sycl-tla.cmake")
                    .wrap_err("Cannot get SYCL TLA dependency template")?
                    .render_captured_to(
                        context! {
                            sycl_aot_internal_options,
                        },
                        &mut *write,
                    )
                    .wrap_err("Cannot render SYCL TLA dependency template")?;
            }
            Dependency::MetalCpp => {
                // TODO: add CMake dependency.
            }
            Dependency::Torch => (),
            _ => (),
        }
        write.write_all(b"\n")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(general_xpu: &str) -> Result<String> {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(
            tmp.path().join("build.toml"),
            format!(
                r#"
                [general]
                name = "xpu-demo"
                version = 1
                edition = 6
                license = "Apache-2.0"
                backends = ["xpu"]

                {general_xpu}

                [torch]
                src = ["torch-ext/torch_binding.cpp"]

                [kernel.demo_xpu]
                language = "cpp-xpu"
                depends = ["torch", "sycl_tla"]
                src = ["demo/demo.cpp"]
                "#
            ),
        )
        .unwrap();
        let build = Build::open(tmp.path()).unwrap();

        let mut env = Environment::new();
        minijinja_embed::load_templates!(&mut env);
        let mut rendered = vec![];
        render_deps(&env, &build, &mut rendered)?;
        Ok(String::from_utf8(rendered).unwrap())
    }

    #[test]
    fn only_cri_is_aot_and_keeps_ir() {
        let rendered = render("").unwrap();
        assert!(rendered.contains(r#"set(SYCL_AOT_DEVICES "cri")"#));
        assert!(rendered.contains(r#"set(SYCL_OFFLOAD_TARGETS "spir64_gen")"#));
        assert!(rendered.contains("set(SYCL_AOT_KEEP_IR ON)"));
    }

    #[test]
    fn cri_grf_size_sets_ocloc_internal_options() {
        let rendered = render("[general.xpu]\ncri-grf-size = 512").unwrap();
        assert!(
            rendered.contains(r#"set(SYCL_AOT_INTERNAL_OPTIONS "-cl-intel-512-GRF-per-thread")"#)
        );
    }

    #[test]
    fn no_cri_grf_size_keeps_ocloc_defaults() {
        let rendered = render("").unwrap();
        assert!(!rendered.contains("SYCL_AOT_INTERNAL_OPTIONS"));
    }

    #[test]
    fn cri_grf_size_rejects_unknown_size() {
        let err = render("[general.xpu]\ncri-grf-size = 384").unwrap_err();
        assert!(err.to_string().contains("must be 128, 256, or 512"));
    }
}
