use std::{
    collections::{BTreeMap, HashMap},
    fmt::Display,
    path::{Path, PathBuf},
    str::FromStr,
};

use eyre::Result;
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod deps;
pub use deps::{Dependency, PythonDependency};

mod compat;
pub use compat::BuildCompat;

mod git_url;
pub use git_url::GitUrl;

mod kernel_deps;
pub use kernel_deps::{KernelDependency, KernelVersion};

mod name;
pub use name::KernelName;

mod parse;

pub mod v3;
pub mod v4;
pub mod v5;
pub mod v6;

use itertools::Itertools;

use crate::version::Version;

pub type CurrentConfig = v6::Build;
pub const CURRENT_EDITION: usize = 6;

/// Baseline `kernels` version that can load kernels built with the current
/// metadata format.
const KERNELS_VERSION_BASELINE: Version<3> = Version::new([0, 14, 0]);

/// First `kernels` version that can resolve kernel dependencies.
const KERNELS_VERSION_KERNEL_DEPENDS: Version<3> = Version::new([0, 17, 0]);

/// First `kernels` version that can import ZIP builds.
pub(crate) const KERNELS_VERSION_ZIP_LAYOUT: Version<3> = Version::new([0, 19, 0]);

/// First CUDA version that ships `tileiras`, the cuTile compiler.
const MIN_TILEIRAS_VERSION: Version<2> = Version::new([13, 2]);

pub struct Build {
    pub general: General,
    pub kernels: HashMap<String, Kernel>,
    pub framework: Framework,
}

impl Build {
    pub fn open(kernel_dir: impl AsRef<Path>) -> Result<Build> {
        let build_compat = parse::parse_and_validate(kernel_dir)?;
        Ok(build_compat.try_into()?)
    }

    pub fn is_noarch(&self) -> bool {
        matches!(
            self.framework,
            Framework::TorchNoarch(_) | Framework::MlxNoarch(_)
        )
    }

    pub fn branch(&self) -> Option<&str> {
        self.general.hub.as_ref().and_then(|h| h.branch.as_deref())
    }

    pub fn repo_id(&self) -> Option<&str> {
        self.general.hub.as_ref().and_then(|h| h.repo_id.as_deref())
    }

    /// Minimum version of the `kernels` Python library required to load a
    /// build variant for `backend`.
    ///
    /// The version is derived from the features that the kernel uses, rather
    /// than being specified by the kernel author, who would have to keep track
    /// of which `kernels` version introduced support for which feature.
    pub fn required_kernels_version(&self, backend: Backend) -> Version<3> {
        let mut required = KERNELS_VERSION_BASELINE;

        // Kernel dependencies are only fetched by newer versions of `kernels`,
        // older versions would fail to import the kernel.
        if !self.general.all_kernel_depends(backend).is_empty() {
            required = required.max(KERNELS_VERSION_KERNEL_DEPENDS);
        }

        required
    }
}

pub enum Framework {
    MlxNoarch(MlxNoarch),
    Torch(Torch),
    TorchNoarch(TorchNoarch),
    TvmFfi(TvmFfi),
}

impl Framework {
    pub fn mlx_noarch(&self) -> Option<&MlxNoarch> {
        match self {
            Framework::MlxNoarch(mlx_noarch) => Some(mlx_noarch),
            _ => None,
        }
    }

    pub fn torch(&self) -> Option<&Torch> {
        match self {
            Framework::Torch(torch) => Some(torch),
            _ => None,
        }
    }

    pub fn torch_noarch(&self) -> Option<&TorchNoarch> {
        match self {
            Framework::TorchNoarch(torch_noarch) => Some(torch_noarch),
            _ => None,
        }
    }

    pub fn tvm_ffi(&self) -> Option<&TvmFfi> {
        match self {
            Framework::TvmFfi(tvm_ffi) => Some(tvm_ffi),
            _ => None,
        }
    }

    pub(crate) fn precomputable_backend_archs(&self, backend: Backend) -> Option<Vec<String>> {
        match self {
            Framework::TorchNoarch(torch_noarch) => match backend {
                Backend::Cuda => torch_noarch.cuda_capabilities.clone(),
                Backend::Rocm => torch_noarch.rocm_archs.clone(),
                _ => None,
            },
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BuildLayout {
    #[default]
    Files,
    Zip,
}

pub struct General {
    pub name: KernelName,

    /// Kernel API/ABI version.
    pub version: usize,

    /// Hugging Face Hub license identifier.
    pub license: String,

    /// Original upstream repository for the kernel code.
    pub upstream: Option<GitUrl>,

    /// Kernel-builder formatted source repository (must contain build.toml and flake.nix).
    pub source: Option<GitUrl>,

    pub backends: Vec<Backend>,
    pub build_layout: BuildLayout,
    pub hub: Option<Hub>,
    pub kernel_depends: Option<Vec<KernelDependency>>,
    pub python_depends: Option<Vec<String>>,

    pub cuda: Option<CudaGeneral>,
    pub neuron: Option<NeuronGeneral>,
    pub tpu: Option<TpuGeneral>,
    pub xpu: Option<XpuGeneral>,
}

impl General {
    pub fn general_python_depends(
        &self,
    ) -> Box<dyn Iterator<Item = Result<(&str, &PythonDependency)>> + '_> {
        let general_python_deps = match self.python_depends.as_ref() {
            Some(deps) => deps,
            None => {
                return Box::new(std::iter::empty());
            }
        };

        Box::new(general_python_deps.iter().map(move |dep| {
            match deps::PYTHON_DEPENDENCIES.get_dependency(dep) {
                Ok(resolved_deps) => Ok((dep.as_str(), resolved_deps)),
                Err(e) => Err(e.into()),
            }
        }))
    }

    pub fn backend_python_depends(
        &self,
        backend: Backend,
    ) -> Box<dyn Iterator<Item = Result<(&str, &PythonDependency)>> + '_> {
        let backend_python_deps = match backend {
            Backend::Cuda => self
                .cuda
                .as_ref()
                .and_then(|cuda| cuda.python_depends.as_ref()),
            Backend::Tpu => self
                .tpu
                .as_ref()
                .and_then(|tpu| tpu.python_depends.as_ref()),
            Backend::Xpu => self
                .xpu
                .as_ref()
                .and_then(|xpu| xpu.python_depends.as_ref()),
            _ => None,
        };

        let backend_python_deps = match backend_python_deps {
            Some(deps) => deps,
            None => {
                return Box::new(std::iter::empty());
            }
        };

        Box::new(backend_python_deps.iter().map(move |dep| {
            match deps::PYTHON_DEPENDENCIES.get_backend_dependency(backend, dep) {
                Ok(resolved_deps) => Ok((dep.as_str(), resolved_deps)),
                Err(e) => Err(e.into()),
            }
        }))
    }

    /// Get the general + backend-specific Python dependencies for the given backend.
    pub fn all_python_depends(&self, backend: Backend) -> Result<Vec<String>> {
        self.general_python_depends()
            .map(|deps| Ok(deps?.0.to_owned()))
            .chain(
                self.backend_python_depends(backend)
                    .map(|deps| Ok(deps?.0.to_owned())),
            )
            .collect::<Result<Vec<_>>>()
    }

    /// Get the general + backend-specific kernel dependencies for the given backend.
    pub fn all_kernel_depends(&self, backend: Backend) -> Vec<KernelDependency> {
        let general = self.kernel_depends.iter().flatten().cloned();
        let backend_depends = match backend {
            Backend::Cuda => self.cuda.as_ref().and_then(|c| c.kernel_depends.as_ref()),
            Backend::Neuron => self.neuron.as_ref().and_then(|n| n.kernel_depends.as_ref()),
            Backend::Xpu => self.xpu.as_ref().and_then(|x| x.kernel_depends.as_ref()),
            _ => None,
        };
        general
            .chain(backend_depends.into_iter().flatten().cloned())
            .collect()
    }
}

pub struct CudaGeneral {
    pub minver: Option<Version<2>>,
    pub maxver: Option<Version<2>>,
    pub kernel_depends: Option<Vec<KernelDependency>>,
    pub python_depends: Option<Vec<String>>,
}

pub struct XpuGeneral {
    pub cri_grf_size: Option<u32>,
    pub torch_minver: Option<Version<2>>,
    pub kernel_depends: Option<Vec<KernelDependency>>,
    pub python_depends: Option<Vec<String>>,
}

pub struct NeuronGeneral {
    pub kernel_depends: Option<Vec<KernelDependency>>,
    pub python_depends: Option<Vec<String>>,
}

pub struct TpuGeneral {
    pub python_depends: Option<Vec<String>>,
}

pub struct Hub {
    pub repo_id: Option<String>,
    pub branch: Option<String>,
}

pub struct Torch {
    pub include: Option<Vec<String>>,
    pub minver: Option<Version<2>>,
    pub maxver: Option<Version<2>>,
    pub pyext: Option<Vec<String>>,
    pub src: Vec<PathBuf>,
    pub stable_abi: Option<TorchAbi>,
    pub cxx_flags: Option<Vec<String>>,
}

/// Torch stable ABI version: a single version for all backends, or per-backend
/// versions. Backends absent from a mapping are built without the stable ABI.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum TorchAbi {
    All(Version<2>),
    Mapping(BTreeMap<Backend, Version<2>>),
}

impl TorchAbi {
    /// Stable ABI version to target for `backend`, or `None` if it should be
    /// built without the stable ABI.
    pub fn for_backend(&self, backend: Backend) -> Option<&Version<2>> {
        match self {
            TorchAbi::All(version) => Some(version),
            TorchAbi::Mapping(mapping) => mapping.get(&backend),
        }
    }
}

fn data_extensions(py_ext: Option<&[String]>) -> Option<Vec<String>> {
    match py_ext {
        Some(exts) => {
            let extensions = exts
                .iter()
                .filter(|&ext| ext != "py" && ext != "pyi")
                .cloned()
                .collect_vec();
            if extensions.is_empty() {
                None
            } else {
                Some(extensions)
            }
        }

        None => None,
    }
}

impl Torch {
    pub fn data_extensions(&self) -> Option<Vec<String>> {
        data_extensions(self.pyext.as_deref())
    }
}

pub struct MlxNoarch {
    pub pyext: Option<Vec<String>>,
}

impl MlxNoarch {
    pub fn data_extensions(&self) -> Option<Vec<String>> {
        data_extensions(self.pyext.as_deref())
    }
}

pub struct TorchNoarch {
    pub pyext: Option<Vec<String>>,
    /// CUDA capabilities to write into metadata.
    pub cuda_capabilities: Option<Vec<String>>,

    /// ROCM archs to write into metadata.
    pub rocm_archs: Option<Vec<String>>,
}

impl TorchNoarch {
    pub fn data_extensions(&self) -> Option<Vec<String>> {
        data_extensions(self.pyext.as_deref())
    }
}

pub struct TvmFfi {
    pub include: Option<Vec<String>>,
    pub pyext: Option<Vec<String>>,
    pub src: Vec<PathBuf>,
    pub cxx_flags: Option<Vec<String>>,
}

impl TvmFfi {
    pub fn data_extensions(&self) -> Option<Vec<String>> {
        data_extensions(self.pyext.as_deref())
    }
}

pub enum Kernel {
    CppCpu {
        cxx_flags: Option<Vec<String>>,
        depends: Vec<Dependency>,
        include: Option<Vec<String>>,
        src: Vec<String>,
    },
    RustCpu {
        /// Path of the crate's `Cargo.toml`, relative to the kernel directory.
        cargo_manifest: String,
        src: Vec<String>,
    },
    RustCudaOxide {
        /// Path of the host crate's `Cargo.toml`, relative to the kernel directory.
        /// cuda-oxide device crates are read from its `[package.metadata.cuda-oxide]`.
        cargo_manifest: String,
        cuda_capabilities: Option<Vec<String>>,
        src: Vec<String>,
    },
    RustCutile {
        /// Path of the crate's `Cargo.toml`, relative to the kernel directory.
        cargo_manifest: String,
        src: Vec<String>,
        /// Minimum `tileiras` version, determined by the Tile IR features
        /// that the kernel uses.
        tileiras_minver: Version<2>,
    },
    CppCuda {
        cuda_capabilities: Option<Vec<String>>,
        cuda_flags: Option<Vec<String>>,
        cuda_minver: Option<Version<2>>,
        cxx_flags: Option<Vec<String>>,
        depends: Vec<Dependency>,
        include: Option<Vec<String>>,
        src: Vec<String>,
    },
    CppMetal {
        cxx_flags: Option<Vec<String>>,
        depends: Vec<Dependency>,
        include: Option<Vec<String>>,
        src: Vec<String>,
    },
    CppRocm {
        cxx_flags: Option<Vec<String>>,
        depends: Vec<Dependency>,
        rocm_archs: Option<Vec<String>>,
        hip_flags: Option<Vec<String>>,
        include: Option<Vec<String>>,
        src: Vec<String>,
    },
    CppXpu {
        cxx_flags: Option<Vec<String>>,
        depends: Vec<Dependency>,
        sycl_flags: Option<Vec<String>>,
        include: Option<Vec<String>>,
        src: Vec<String>,
    },
}

impl Kernel {
    pub fn cxx_flags(&self) -> Option<&[String]> {
        match self {
            Kernel::CppCpu { cxx_flags, .. }
            | Kernel::CppCuda { cxx_flags, .. }
            | Kernel::CppMetal { cxx_flags, .. }
            | Kernel::CppRocm { cxx_flags, .. }
            | Kernel::CppXpu { cxx_flags, .. } => cxx_flags.as_deref(),
            Kernel::RustCpu { .. } | Kernel::RustCudaOxide { .. } | Kernel::RustCutile { .. } => {
                None
            }
        }
    }

    pub fn include(&self) -> Option<&[String]> {
        match self {
            Kernel::CppCpu { include, .. }
            | Kernel::CppCuda { include, .. }
            | Kernel::CppMetal { include, .. }
            | Kernel::CppRocm { include, .. }
            | Kernel::CppXpu { include, .. } => include.as_deref(),
            Kernel::RustCpu { .. } | Kernel::RustCudaOxide { .. } | Kernel::RustCutile { .. } => {
                None
            }
        }
    }

    pub fn sycl_flags(&self) -> Option<&[String]> {
        match self {
            Kernel::CppXpu { sycl_flags, .. } => sycl_flags.as_deref(),
            _ => None,
        }
    }

    pub fn backend(&self) -> Backend {
        match self {
            Kernel::CppCpu { .. } | Kernel::RustCpu { .. } => Backend::Cpu,
            Kernel::CppCuda { .. } | Kernel::RustCudaOxide { .. } | Kernel::RustCutile { .. } => {
                Backend::Cuda
            }
            Kernel::CppMetal { .. } => Backend::Metal,
            Kernel::CppRocm { .. } => Backend::Rocm,
            Kernel::CppXpu { .. } => Backend::Xpu,
        }
    }

    pub fn language(&self) -> Language {
        match self {
            Kernel::CppCpu { .. }
            | Kernel::CppCuda { .. }
            | Kernel::CppMetal { .. }
            | Kernel::CppRocm { .. }
            | Kernel::CppXpu { .. } => Language::Cpp,
            Kernel::RustCpu { .. } | Kernel::RustCudaOxide { .. } | Kernel::RustCutile { .. } => {
                Language::Rust
            }
        }
    }

    pub fn depends(&self) -> &[Dependency] {
        match self {
            Kernel::CppCpu { depends, .. }
            | Kernel::CppCuda { depends, .. }
            | Kernel::CppMetal { depends, .. }
            | Kernel::CppRocm { depends, .. }
            | Kernel::CppXpu { depends, .. } => depends,
            // All dependencies are C++ dependencies, which Rust kernels cannot use.
            Kernel::RustCpu { .. } | Kernel::RustCudaOxide { .. } | Kernel::RustCutile { .. } => {
                &[]
            }
        }
    }

    pub fn src(&self) -> &[String] {
        match self {
            Kernel::CppCpu { src, .. }
            | Kernel::RustCpu { src, .. }
            | Kernel::RustCudaOxide { src, .. }
            | Kernel::RustCutile { src, .. }
            | Kernel::CppCuda { src, .. }
            | Kernel::CppMetal { src, .. }
            | Kernel::CppRocm { src, .. }
            | Kernel::CppXpu { src, .. } => src,
        }
    }
}

/// Source language of a kernel.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub enum Language {
    Cpp,
    Rust,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub enum Backend {
    Cann,
    Cpu,
    Cuda,
    Metal,
    Neuron,
    Rocm,
    Tpu,
    Xpu,
}

impl Backend {
    pub const fn all() -> [Backend; 8] {
        [
            Backend::Cann,
            Backend::Cpu,
            Backend::Cuda,
            Backend::Metal,
            Backend::Neuron,
            Backend::Rocm,
            Backend::Tpu,
            Backend::Xpu,
        ]
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Backend::Cann => "cann",
            Backend::Cpu => "cpu",
            Backend::Cuda => "cuda",
            Backend::Metal => "metal",
            Backend::Neuron => "neuron",
            Backend::Rocm => "rocm",
            Backend::Tpu => "tpu",
            Backend::Xpu => "xpu",
        }
    }
}

impl Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backend::Cann => write!(f, "cann"),
            Backend::Cpu => write!(f, "cpu"),
            Backend::Cuda => write!(f, "cuda"),
            Backend::Metal => write!(f, "metal"),
            Backend::Neuron => write!(f, "neuron"),
            Backend::Rocm => write!(f, "rocm"),
            Backend::Tpu => write!(f, "tpu"),
            Backend::Xpu => write!(f, "xpu"),
        }
    }
}

impl FromStr for Backend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "cann" => Ok(Backend::Cann),
            "cpu" => Ok(Backend::Cpu),
            "cuda" => Ok(Backend::Cuda),
            "metal" => Ok(Backend::Metal),
            "neuron" => Ok(Backend::Neuron),
            "rocm" => Ok(Backend::Rocm),
            "tpu" => Ok(Backend::Tpu),
            "xpu" => Ok(Backend::Xpu),
            _ => Err(format!("Unknown backend: {s}")),
        }
    }
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Cannot migrate configuration: {reason:?}")]
    Migration { reason: String },
    #[error("Kernel `{name}`: {reason}")]
    InvalidKernel { name: String, reason: String },
    #[error("Invalid framework configuration: {reason}")]
    InvalidFramework { reason: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn general_with_cuda_deps() -> General {
        General {
            name: KernelName::new("test-kernel").unwrap(),
            version: 1,
            license: "apache-2.0".to_string(),
            upstream: None,
            source: None,
            backends: vec![Backend::Tpu],
            build_layout: BuildLayout::Files,
            hub: None,
            kernel_depends: None,
            python_depends: None,
            cuda: Some(CudaGeneral {
                minver: None,
                maxver: None,
                kernel_depends: None,
                python_depends: Some(vec!["nvidia-cutlass-dsl".to_string()]),
            }),
            neuron: None,
            tpu: None,
            xpu: None,
        }
    }

    #[test]
    fn backend_python_depends_resolves_cuda() {
        let general = general_with_cuda_deps();
        let deps = general
            .backend_python_depends(Backend::Cuda)
            .map(|dep| dep.map(|(name, _)| name.to_string()))
            .collect::<Result<Vec<_>>>()
            .unwrap();

        assert_eq!(deps, vec!["nvidia-cutlass-dsl".to_string()]);
    }

    #[test]
    fn backend_python_depends_empty_for_backend_without_deps() {
        let general = general_with_cuda_deps();

        assert!(
            general
                .backend_python_depends(Backend::Cpu)
                .next()
                .is_none()
        );
    }

    /// The minimum `kernels` version is derived from the features that a
    /// kernel uses, so kernel authors must not be able to set it themselves.
    #[test]
    fn general_minver_is_rejected() {
        let toml = r#"
            [general]
            name = "test-kernel"
            version = 1
            edition = 5
            license = "apache-2.0"
            backends = ["cuda"]
            minver = "0.11.0"

            [torch]
            src = []
        "#;

        let err = toml::from_str::<v5::Build>(toml).unwrap_err().to_string();
        assert!(err.contains("unknown field `minver`"), "{err}");
    }

    #[test]
    fn v6_cpp_cuda_round_trip() {
        let config = r#"
            [general]
            name = "relu"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["cuda"]

            [torch]
            src = []

            [kernel.relu]
            language = "cpp-cuda"
            depends = ["torch"]
            src = ["relu_cuda/relu.cu"]
            cuda-flags = ["-O3"]
        "#;

        let parsed: v6::Build = toml::from_str(config).unwrap();
        let serialized = toml::to_string(&parsed).unwrap();
        let build = Build::try_from(toml::from_str::<v6::Build>(&serialized).unwrap()).unwrap();

        assert_eq!(build.kernels["relu"].backend(), Backend::Cuda);
        assert_eq!(build.kernels["relu"].language(), Language::Cpp);
    }

    #[test]
    fn v5_upgrades_to_v6_cpp_language() {
        let config = r#"
            [general]
            name = "relu"
            version = 1
            edition = 5
            license = "Apache-2.0"
            backends = ["cuda"]

            [torch]
            src = []

            [kernel.relu]
            backend = "cuda"
            depends = ["torch"]
            src = ["relu_cuda/relu.cu"]
            cxx-flags = ["-O2"]
        "#;

        let build = Build::from(toml::from_str::<v5::Build>(config).unwrap());
        assert_eq!(build.kernels["relu"].language(), Language::Cpp);

        let v6_build: v6::Build = build.into();
        let serialized = toml::to_string_pretty(&v6_build).unwrap();
        assert!(serialized.contains("edition = 6"), "{serialized}");
        assert!(
            serialized.contains("language = \"cpp-cuda\""),
            "{serialized}"
        );
        assert!(!serialized.contains("backend = "), "{serialized}");
    }

    #[test]
    fn v6_kernel_rejects_options_of_other_backends() {
        let config = r#"
            [general]
            name = "relu"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["cpu"]

            [torch]
            src = []

            [kernel.relu]
            language = "cpp-cpu"
            depends = ["torch"]
            src = []
            cuda-flags = ["-O3"]
        "#;

        let err = toml::from_str::<v6::Build>(config).unwrap_err().to_string();
        assert!(err.contains("unknown field `cuda-flags`"), "{err}");
    }

    #[test]
    fn v6_mlx_noarch_round_trip() {
        let config = r#"
            [general]
            name = "mlx-kernel"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["metal"]

            [mlx-noarch]
            pyext = ["py", "json"]
        "#;

        let parsed: v6::Build = toml::from_str(config).unwrap();
        let serialized = toml::to_string(&parsed).unwrap();
        assert!(serialized.contains("[mlx-noarch]"), "{serialized}");
        let build = Build::try_from(toml::from_str::<v6::Build>(&serialized).unwrap()).unwrap();

        assert!(build.is_noarch());
        let mlx_noarch = build.framework.mlx_noarch().unwrap();
        assert_eq!(mlx_noarch.data_extensions(), Some(vec!["json".to_string()]));
    }

    #[test]
    fn v6_mlx_noarch_rejects_invalid_config() {
        let cases = [
            (
                r#"backends = ["metal", "cuda"]"#,
                "[mlx-noarch]",
                "only supports the `metal` backend, got `cuda`",
            ),
            (
                r#"backends = ["cpu"]"#,
                "[mlx-noarch]",
                "only supports the `metal` backend, got `cpu`",
            ),
            (
                r#"backends = ["metal"]"#,
                "[mlx-noarch]\ncuda-capabilities = [\"9.0\"]",
                "unknown field `cuda-capabilities`",
            ),
        ];

        for (backends, framework, expected) in cases {
            let config = format!(
                r#"
                [general]
                name = "mlx-kernel"
                version = 1
                edition = 6
                license = "Apache-2.0"
                {backends}

                {framework}
                "#
            );

            let err = match toml::from_str::<v6::Build>(&config) {
                Ok(build) => Build::try_from(build).err().unwrap().to_string(),
                Err(err) => err.to_string(),
            };
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn v6_xpu_torch_minver_round_trip() {
        let config = r#"
            [general]
            name = "xpu-kernel"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["xpu"]

            [general.xpu]
            torch-minver = "2.14"

            [torch]
            src = ["torch-ext/torch_binding.cpp"]
        "#;

        let parsed: v6::Build = toml::from_str(config).unwrap();
        let serialized = toml::to_string(&parsed).unwrap();
        assert!(serialized.contains("torch-minver = \"2.14\""), "{serialized}");
        let build = Build::try_from(toml::from_str::<v6::Build>(&serialized).unwrap()).unwrap();

        let torch_minver = build.general.xpu.unwrap().torch_minver.unwrap();
        assert_eq!(torch_minver.to_string(), "2.14");
    }

    #[test]
    fn v6_rust_cpu_round_trip() {
        let config = r#"
            [general]
            name = "rust-cpu"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["cpu"]

            [tvm-ffi]

            [kernel.cpu_kernel]
            language = "rust-cpu"
            cargo-manifest = "cpu/Cargo.toml"
            src = ["cpu/src/lib.rs"]
        "#;

        let parsed: v6::Build = toml::from_str(config).unwrap();
        let serialized = toml::to_string(&parsed).unwrap();
        let build = Build::try_from(toml::from_str::<v6::Build>(&serialized).unwrap()).unwrap();

        assert_eq!(build.kernels["cpu_kernel"].language(), Language::Rust);
    }

    #[test]
    fn v6_rust_cutile_round_trip() {
        let config = r#"
            [general]
            name = "rust-cutile"
            version = 1
            edition = 6
            license = "Apache-2.0"
            backends = ["cuda"]

            [tvm-ffi]

            [kernel.cutile_kernel]
            language = "rust-cutile"
            cargo-manifest = "Cargo.toml"
            src = ["Cargo.toml", "src/lib.rs"]
            tileiras-minver = "13.3"
        "#;

        let parsed: v6::Build = toml::from_str(config).unwrap();
        let serialized = toml::to_string(&parsed).unwrap();
        assert!(
            serialized.contains("language = \"rust-cutile\""),
            "{serialized}"
        );
        let build = Build::try_from(toml::from_str::<v6::Build>(&serialized).unwrap()).unwrap();

        assert!(
            serialized.contains("tileiras-minver = \"13.3\""),
            "{serialized}"
        );

        let kernel = &build.kernels["cutile_kernel"];
        assert!(matches!(
            kernel,
            Kernel::RustCutile { tileiras_minver, .. } if *tileiras_minver == Version::new([13, 3])
        ));
        assert_eq!(kernel.backend(), Backend::Cuda);
        assert_eq!(kernel.language(), Language::Rust);
        assert!(kernel.depends().is_empty());
        assert_eq!(kernel.src(), ["Cargo.toml", "src/lib.rs"]);
    }

    #[test]
    fn v6_rust_cutile_rejects_invalid_config() {
        let cases = [
            (
                "[torch]\nsrc = []",
                r#"tileiras-minver = "13.2""#,
                "require a `[tvm-ffi]` framework",
            ),
            (
                "[tvm-ffi]",
                r#"tileiras-minver = "13.2"
                cuda-capabilities = ["9.0"]"#,
                "unknown field `cuda-capabilities`",
            ),
            (
                "[tvm-ffi]",
                r#"tileiras-minver = "13.2"
                cxx-flags = ["-O3"]"#,
                "unknown field `cxx-flags`",
            ),
            (
                "[tvm-ffi]",
                r#"tileiras-minver = "13.2"
                depends = []"#,
                "unknown field `depends`",
            ),
            ("[tvm-ffi]", "", "missing field `tileiras-minver`"),
            (
                "[tvm-ffi]",
                r#"tileiras-minver = "13.1""#,
                "`tileiras-minver` must be at least 13.2",
            ),
            (
                "[tvm-ffi]",
                r#"tileiras-minver = "13""#,
                "Version has 1 components, expected 2",
            ),
        ];

        for (framework, extra, expected) in cases {
            let config = format!(
                r#"
                [general]
                name = "rust-cutile"
                version = 1
                edition = 6
                license = "Apache-2.0"
                backends = ["cuda"]

                {framework}

                [kernel.cutile_kernel]
                language = "rust-cutile"
                cargo-manifest = "Cargo.toml"
                src = []
                {extra}
            "#
            );

            let err = match toml::from_str::<v6::Build>(&config) {
                Ok(build) => Build::try_from(build)
                    .err()
                    .expect("conversion should fail")
                    .to_string(),
                Err(err) => err.to_string(),
            };
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn v6_rust_kernel_rejects_invalid_config() {
        let cases = [
            (
                "[torch]\nsrc = []",
                "rust-cuda-oxide",
                "",
                "require a `[tvm-ffi]` framework",
            ),
            (
                "[tvm-ffi]",
                "rust-cpu",
                r#"cxx-flags = ["-O3"]"#,
                "unknown field `cxx-flags`",
            ),
            (
                "[tvm-ffi]",
                "rust-cpu",
                r#"include = ["."]"#,
                "unknown field `include`",
            ),
            (
                "[tvm-ffi]",
                "rust-cpu",
                "depends = []",
                "unknown field `depends`",
            ),
            (
                "[tvm-ffi]",
                "rust-cuda-oxide",
                "depends = []",
                "unknown field `depends`",
            ),
            (
                "[torch]\nsrc = []",
                "rust-cpu",
                "",
                "require a `[tvm-ffi]` framework",
            ),
        ];

        for (framework, language, extra, expected) in cases {
            let config = format!(
                r#"
                [general]
                name = "rust-cpu"
                version = 1
                edition = 6
                license = "Apache-2.0"
                backends = ["cpu"]

                {framework}

                [kernel.cpu_kernel]
                language = "{language}"
                cargo-manifest = "Cargo.toml"
                src = []
                {extra}
            "#
            );

            let err = match toml::from_str::<v6::Build>(&config) {
                Ok(build) => Build::try_from(build)
                    .err()
                    .expect("conversion should fail")
                    .to_string(),
                Err(err) => err.to_string(),
            };
            assert!(err.contains(expected), "{err}");
        }
    }
}
