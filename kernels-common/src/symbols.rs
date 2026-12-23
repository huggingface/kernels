//! Public symbols of a kernel (`symbols.json`).

use std::fmt;

use eyre::Result;
use monostate::MustBe;
use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer, Serialize};

/// Provide serialization for `MustBe` monostate.
fn serialize_schema_version<S>(_version: &MustBe!(1u64), serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_u64(1)
}

/// Public functions and layers of a kernel.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Symbols {
    /// Schema version. Must be `1` for this schema.
    #[serde(serialize_with = "serialize_schema_version")]
    pub schema_version: MustBe!(1u64),

    /// Name of the kernel's top-level module.
    pub module: String,

    /// Public functions.
    pub functions: Vec<Function>,

    /// Public layer classes from the `layers` submodule.
    pub layers: Vec<Layer>,
}

impl Symbols {
    /// Read the symbols from a JSON byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    /// Read the symbols from a JSON `std::io::Read`.
    pub fn from_reader<R: std::io::Read>(reader: R) -> Result<Self> {
        Ok(serde_json::from_reader(reader)?)
    }
}

/// A public function.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Function {
    /// Function name.
    pub name: String,

    /// Qualified name of the function within its module.
    pub qualname: String,

    /// Module that defines the function.
    pub module: String,

    /// Docstring, if any.
    #[serde(default)]
    pub doc: Option<String>,

    /// Signature, if it could be determined.
    #[serde(default)]
    pub signature: Option<Signature>,
}

/// A public layer class.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Layer {
    /// Layer name.
    pub name: String,

    /// Qualified name of the class within its module.
    pub qualname: String,

    /// Module that defines the class.
    pub module: String,

    /// Cleaned-up docstring, if any.
    #[serde(default)]
    pub doc: Option<String>,

    /// Signature of the class (its constructor), if it could be determined.
    #[serde(default)]
    pub signature: Option<Signature>,

    /// Layer attributes.
    #[serde(deserialize_with = "deserialize_layer_attributes")]
    pub attributes: LayerAttributes,
}

/// Layer attributes declared as class-level booleans.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct LayerAttributes {
    /// Whether the layer supports a backward pass.
    #[serde(default)]
    pub has_backward: Option<bool>,

    /// Whether the layer can be used with `torch.compile`.
    #[serde(default)]
    pub can_torch_compile: Option<bool>,
}

fn deserialize_layer_attributes<'de, D>(deserializer: D) -> Result<LayerAttributes, D::Error>
where
    D: Deserializer<'de>,
{
    struct LayerAttributesVisitor;

    impl<'de> Visitor<'de> for LayerAttributesVisitor {
        type Value = LayerAttributes;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an object containing layer attributes")
        }

        fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
            LayerAttributes::deserialize(MapAccessDeserializer::new(map))
        }
    }

    deserializer.deserialize_map(LayerAttributesVisitor)
}

/// A callable's signature, modeled after Python's `inspect.Signature`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Signature {
    /// Parameters.
    pub parameters: Vec<Parameter>,

    /// Return annotation, if any.
    #[serde(default)]
    pub return_annotation: Option<String>,
}

/// A parameter, modeled after Python's `inspect.Parameter`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Parameter {
    /// Parameter name.
    pub name: String,

    /// Parameter kind.
    pub kind: ParameterKind,

    /// `repr` of the default value. `None` if there is no default, so a
    /// default of `None` is the string `"None"`.
    #[serde(default)]
    pub default: Option<String>,

    /// Annotation as formatted by `inspect.formatannotation`, if any.
    #[serde(default)]
    pub annotation: Option<String>,
}

/// Parameter kinds, named as in Python's `inspect.Parameter.kind`.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ParameterKind {
    #[serde(rename = "POSITIONAL_ONLY")]
    PositionalOnly,
    #[serde(rename = "POSITIONAL_OR_KEYWORD")]
    PositionalOrKeyword,
    #[serde(rename = "VAR_POSITIONAL")]
    VarPositional,
    #[serde(rename = "KEYWORD_ONLY")]
    KeywordOnly,
    #[serde(rename = "VAR_KEYWORD")]
    VarKeyword,
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::Symbols;

    fn from_json(json: &str) -> serde_json::Result<Symbols> {
        serde_json::from_str(json)
    }

    /// Representative output of the generator (minus `kind`), using every
    /// parameter kind.
    fn example() -> Value {
        json!({
            "schema_version": 1,
            "module": "relu",
            "functions": [{
                "name": "relu",
                "qualname": "relu",
                "module": "relu",
                "doc": "Apply ReLU.",
                "signature": {
                    "parameters": [
                        {"name": "a", "kind": "POSITIONAL_ONLY",
                         "default": null, "annotation": null},
                        {"name": "x", "kind": "POSITIONAL_OR_KEYWORD",
                         "default": null, "annotation": "torch.Tensor"},
                        {"name": "args", "kind": "VAR_POSITIONAL",
                         "default": null, "annotation": null},
                        {"name": "out", "kind": "KEYWORD_ONLY",
                         "default": "None", "annotation": null},
                        {"name": "kwargs", "kind": "VAR_KEYWORD",
                         "default": null, "annotation": null}
                    ],
                    "return_annotation": "torch.Tensor"
                }
            }],
            "layers": [{
                "name": "ReLU",
                "qualname": "ReLU",
                "module": "relu.layers",
                "doc": null,
                "signature": null,
                "attributes": {"has_backward": true, "can_torch_compile": null}
            }]
        })
    }

    #[test]
    fn roundtrip_preserves_format() {
        let symbols = from_json(&example().to_string()).unwrap();
        // Optional fields are written as `null`, as the generator does.
        assert_eq!(serde_json::to_value(&symbols).unwrap(), example());
    }

    #[test]
    fn unsupported_schema_version_is_rejected() {
        let mut value = example();
        value["schema_version"] = json!(2);
        assert!(from_json(&value.to_string()).is_err());

        value.as_object_mut().unwrap().remove("schema_version");
        assert!(from_json(&value.to_string()).is_err());
    }

    #[test]
    fn optional_fields_may_be_absent() {
        let mut value = example();
        let function = value["functions"][0].as_object_mut().unwrap();
        function.remove("doc");
        function.remove("signature");
        value["layers"][0]["attributes"] = json!({});

        let symbols = from_json(&value.to_string()).unwrap();
        assert_eq!(symbols.functions[0].doc, None);
        assert_eq!(symbols.functions[0].signature, None);
        assert_eq!(symbols.layers[0].attributes.has_backward, None);
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let mut value = example();
        value["kind"] = json!("module");
        value["functions"][0]["kind"] = json!("function");
        value["layers"][0]["kind"] = json!("class");
        assert!(from_json(&value.to_string()).is_ok());
    }
}
