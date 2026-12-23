use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

use kernels_common::symbols::{
    Function, Layer, LayerAttributes, Parameter, ParameterKind, Signature, Symbols,
};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

/// Parameter kind, named as in Python's `inspect.Parameter.kind`.
#[pyclass(name = "ParameterKind", frozen, eq, hash, from_py_object)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum PyParameterKind {
    #[pyo3(name = "POSITIONAL_ONLY")]
    PositionalOnly,
    #[pyo3(name = "POSITIONAL_OR_KEYWORD")]
    PositionalOrKeyword,
    #[pyo3(name = "VAR_POSITIONAL")]
    VarPositional,
    #[pyo3(name = "KEYWORD_ONLY")]
    KeywordOnly,
    #[pyo3(name = "VAR_KEYWORD")]
    VarKeyword,
}

impl From<ParameterKind> for PyParameterKind {
    fn from(kind: ParameterKind) -> Self {
        match kind {
            ParameterKind::PositionalOnly => Self::PositionalOnly,
            ParameterKind::PositionalOrKeyword => Self::PositionalOrKeyword,
            ParameterKind::VarPositional => Self::VarPositional,
            ParameterKind::KeywordOnly => Self::KeywordOnly,
            ParameterKind::VarKeyword => Self::VarKeyword,
        }
    }
}

impl From<PyParameterKind> for ParameterKind {
    fn from(kind: PyParameterKind) -> Self {
        match kind {
            PyParameterKind::PositionalOnly => Self::PositionalOnly,
            PyParameterKind::PositionalOrKeyword => Self::PositionalOrKeyword,
            PyParameterKind::VarPositional => Self::VarPositional,
            PyParameterKind::KeywordOnly => Self::KeywordOnly,
            PyParameterKind::VarKeyword => Self::VarKeyword,
        }
    }
}

#[pymethods]
impl PyParameterKind {
    fn __repr__(&self) -> &'static str {
        match self {
            Self::PositionalOnly => "ParameterKind.POSITIONAL_ONLY",
            Self::PositionalOrKeyword => "ParameterKind.POSITIONAL_OR_KEYWORD",
            Self::VarPositional => "ParameterKind.VAR_POSITIONAL",
            Self::KeywordOnly => "ParameterKind.KEYWORD_ONLY",
            Self::VarKeyword => "ParameterKind.VAR_KEYWORD",
        }
    }
}

/// A parameter of a callable's signature.
#[pyclass(name = "Parameter", frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyParameter {
    inner: Parameter,
}

#[pymethods]
impl PyParameter {
    #[new]
    #[pyo3(signature = (name, kind, default=None, annotation=None))]
    fn new(
        name: String,
        kind: PyParameterKind,
        default: Option<String>,
        annotation: Option<String>,
    ) -> Self {
        Self {
            inner: Parameter {
                name,
                kind: kind.into(),
                default,
                annotation,
            },
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn kind(&self) -> PyParameterKind {
        self.inner.kind.into()
    }

    #[getter]
    fn default(&self) -> Option<&str> {
        self.inner.default.as_deref()
    }

    #[getter]
    fn annotation(&self) -> Option<&str> {
        self.inner.annotation.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "Parameter(name={:?}, kind={}, default={:?}, annotation={:?})",
            self.inner.name,
            PyParameterKind::from(self.inner.kind).__repr__(),
            self.inner.default,
            self.inner.annotation
        )
    }
}

/// A callable's signature.
#[pyclass(name = "Signature", frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PySignature {
    inner: Signature,
}

#[pymethods]
impl PySignature {
    #[new]
    #[pyo3(signature = (parameters, return_annotation=None))]
    fn new(parameters: Vec<PyParameter>, return_annotation: Option<String>) -> Self {
        Self {
            inner: Signature {
                parameters: parameters.into_iter().map(|p| p.inner).collect(),
                return_annotation,
            },
        }
    }

    #[getter]
    fn parameters(&self) -> Vec<PyParameter> {
        self.inner
            .parameters
            .iter()
            .cloned()
            .map(|inner| PyParameter { inner })
            .collect()
    }

    #[getter]
    fn return_annotation(&self) -> Option<&str> {
        self.inner.return_annotation.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "Signature(parameters={:?}, return_annotation={:?})",
            self.parameters(),
            self.inner.return_annotation
        )
    }
}

/// Layer attributes declared as class-level booleans.
#[pyclass(name = "LayerAttributes", frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyLayerAttributes {
    inner: LayerAttributes,
}

#[pymethods]
impl PyLayerAttributes {
    #[new]
    #[pyo3(signature = (has_backward=None, can_torch_compile=None))]
    fn new(has_backward: Option<bool>, can_torch_compile: Option<bool>) -> Self {
        Self {
            inner: LayerAttributes {
                has_backward,
                can_torch_compile,
            },
        }
    }

    #[getter]
    fn has_backward(&self) -> Option<bool> {
        self.inner.has_backward
    }

    #[getter]
    fn can_torch_compile(&self) -> Option<bool> {
        self.inner.can_torch_compile
    }

    fn __repr__(&self) -> String {
        format!(
            "LayerAttributes(has_backward={:?}, can_torch_compile={:?})",
            self.inner.has_backward, self.inner.can_torch_compile
        )
    }
}

/// A public function of a kernel.
#[pyclass(name = "Function", frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyFunction {
    inner: Function,
}

#[pymethods]
impl PyFunction {
    #[new]
    #[pyo3(signature = (name, qualname, module, doc=None, signature=None))]
    fn new(
        name: String,
        qualname: String,
        module: String,
        doc: Option<String>,
        signature: Option<PySignature>,
    ) -> Self {
        Self {
            inner: Function {
                name,
                qualname,
                module,
                doc,
                signature: signature.map(|s| s.inner),
            },
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn qualname(&self) -> &str {
        &self.inner.qualname
    }

    #[getter]
    fn module(&self) -> &str {
        &self.inner.module
    }

    #[getter]
    fn doc(&self) -> Option<&str> {
        self.inner.doc.as_deref()
    }

    #[getter]
    fn signature(&self) -> Option<PySignature> {
        self.inner
            .signature
            .clone()
            .map(|inner| PySignature { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "Function(name={:?}, qualname={:?}, module={:?})",
            self.inner.name, self.inner.qualname, self.inner.module
        )
    }
}

/// A public layer class of a kernel.
#[pyclass(name = "Layer", frozen, eq, from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyLayer {
    inner: Layer,
}

#[pymethods]
impl PyLayer {
    #[new]
    #[pyo3(signature = (name, qualname, module, attributes, doc=None, signature=None))]
    fn new(
        name: String,
        qualname: String,
        module: String,
        attributes: PyLayerAttributes,
        doc: Option<String>,
        signature: Option<PySignature>,
    ) -> Self {
        Self {
            inner: Layer {
                name,
                qualname,
                module,
                doc,
                signature: signature.map(|s| s.inner),
                attributes: attributes.inner,
            },
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn qualname(&self) -> &str {
        &self.inner.qualname
    }

    #[getter]
    fn module(&self) -> &str {
        &self.inner.module
    }

    #[getter]
    fn doc(&self) -> Option<&str> {
        self.inner.doc.as_deref()
    }

    #[getter]
    fn signature(&self) -> Option<PySignature> {
        self.inner
            .signature
            .clone()
            .map(|inner| PySignature { inner })
    }

    #[getter]
    fn attributes(&self) -> PyLayerAttributes {
        PyLayerAttributes {
            inner: self.inner.attributes.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Layer(name={:?}, qualname={:?}, module={:?})",
            self.inner.name, self.inner.qualname, self.inner.module
        )
    }
}

/// Public functions and layers of a kernel (`symbols.json`).
#[pyclass(name = "Symbols", frozen, eq)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PySymbols {
    inner: Symbols,
}

#[pymethods]
impl PySymbols {
    #[new]
    fn new(module: String, functions: Vec<PyFunction>, layers: Vec<PyLayer>) -> Self {
        Self {
            inner: Symbols {
                schema_version: Default::default(),
                module,
                functions: functions.into_iter().map(|f| f.inner).collect(),
                layers: layers.into_iter().map(|l| l.inner).collect(),
            },
        }
    }

    /// Parse `symbols.json` at the given path.
    ///
    /// Raises `OSError` if the file cannot be opened and `ValueError` if it
    /// cannot be parsed.
    #[staticmethod]
    fn read_from_file(symbols_path: PathBuf) -> PyResult<Self> {
        let f = File::open(&symbols_path).map_err(|err| {
            PyOSError::new_err(format!("Failed to open `{symbols_path:?}`: {err:#}"))
        })?;
        Symbols::from_reader(BufReader::new(f))
            .map(|inner| Self { inner })
            .map_err(|err| {
                PyValueError::new_err(format!(
                    "Cannot parse symbols from `{symbols_path:?}`: {err:#}"
                ))
            })
    }

    /// Parse `symbols.json` from JSON in a byte array.
    ///
    /// Raises `ValueError` on any parse error.
    #[staticmethod]
    fn from_bytes(bytes: &[u8]) -> PyResult<Self> {
        Symbols::from_bytes(bytes)
            .map(|inner| Self { inner })
            .map_err(|err| PyValueError::new_err(format!("Cannot parse symbols: {err:#}")))
    }

    /// Serialize to indented JSON, without a trailing newline.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|err| PyValueError::new_err(format!("Cannot serialize symbols: {err:#}")))
    }

    #[getter]
    fn module(&self) -> &str {
        &self.inner.module
    }

    #[getter]
    fn functions(&self) -> Vec<PyFunction> {
        self.inner
            .functions
            .iter()
            .cloned()
            .map(|inner| PyFunction { inner })
            .collect()
    }

    #[getter]
    fn layers(&self) -> Vec<PyLayer> {
        self.inner
            .layers
            .iter()
            .cloned()
            .map(|inner| PyLayer { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Symbols(module={:?}, functions={:?}, layers={:?})",
            self.inner.module,
            self.functions(),
            self.layers()
        )
    }
}
