{
  lib,
  buildConfig,

  # Python version and ABI of the SDK, e.g.
  # `{ version = "3.12"; abi = "abi3"; }`. `null` for noarch SDKs.
  python,

  # Whether the SDK has backend variants.
  useBackend,
}:

# SDK build variants. Shape:
#
# - `sdk`
# - `sdk-<backend>`
# - `sdk-<backend>[-<version>]-cpython-<python_version>-<abi>-<platform>-<os>`

let
  # Backends that have a version in the variant string.
  backendVersion =
    {
      cuda = buildConfig.cudaVersion or null;
      rocm = buildConfig.rocmVersion or null;
      xpu = buildConfig.xpuVersion or null;
    }
    .${buildConfig.backend} or null;

  backendString =
    if backendVersion == null then
      buildConfig.backend
    else
      "${buildConfig.backend}-${lib.versions.majorMinor backendVersion}";

  names = import ./names.nix { inherit lib; };

  pythonString = "cpython-${lib.versions.majorMinor python.version}-${python.abi}";

  variant =
    if python != null then
      if useBackend then
        "sdk-${backendString}-${pythonString}-${buildConfig.system}"
      else
        "sdk-${pythonString}-${buildConfig.system}"
    else if useBackend then
      "sdk-${buildConfig.backend}"
    else
      "sdk";
in
# SDKs have no separate arch variant name.
names.mkNames variant variant
