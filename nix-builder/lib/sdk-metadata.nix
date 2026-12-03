{ lib }:

# SDK metadata as an attrset.

let
  # Backends that have architectures.
  archBackends = [
    "cuda"
    "rocm"
  ];

  # First `kernels` version that can load SDKs.
  kernelsMinver = "0.19.0";

  # First `kernels` version that can load SDKs without a backend (agnostic).
  kernelsMinverAgnostic = "0.19.1";
in

{
  # Name of the SDK.
  name,

  # Unique ID of the build variant.
  id,

  # Kernel API version.
  version,

  # Hugging Face Hub license identifier.
  license,

  # Original upstream repository of the SDK source.
  upstream ? null,

  # Repository with the source of the SDK.
  source ? null,

  # Backend of the build variant (e.g. `cuda`), `null` for variants that
  # do not depend on a backend.
  backend ? null,

  # Architectures that the build variant supports (CUDA capabilities or ROCm
  # architectures), `null` for backends that do not have archs or when not known.
  archs ? null,
}:

assert lib.assertMsg (
  builtins.isInt version && version >= 0
) "SDK version must be an integer >= 0, got: ${toString version}";

lib.filterAttrs (_: value: value != null) {
  inherit
    name
    id
    version
    license
    upstream
    source
    ;

  # Set to default, gets updated when `zip-buil` is called on the build variant.
  "build-layout" = "files";

  "kernels-minver" = if backend == null then kernelsMinverAgnostic else kernelsMinver;

  "python-depends" = [ ];
  "kernel-depends" = [ ];

  backend =
    if backend == null then
      { type = "agnostic"; }
    else
      {
        type = backend;
      }
      // lib.optionalAttrs (archs != null && lib.elem backend archBackends) { inherit archs; };
}
