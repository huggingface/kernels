{
  fetchurl,
  lib,
  stdenv,

  # Native build inputs
  autoAddDriverRunpath,
  autoPatchelfHook,
  unzip,

  # Build inputs
  cudaPackages,
}:

{
  version,
  wheels,
  nccl,
}:

let
  inherit (stdenv.hostPlatform) system;
  inherit (cudaPackages) cudaMajorVersion;

  wheel =
    wheels.${system}."cuda${cudaMajorVersion}"
      or (throw "NCCL EP ${version} is not available for ${system} and CUDA ${cudaMajorVersion}");
in
stdenv.mkDerivation {
  pname = "nccl-ep";
  inherit version;

  src = fetchurl {
    inherit (wheel) url sha256;
  };

  dontUnpack = true;

  nativeBuildInputs = [
    autoAddDriverRunpath
    autoPatchelfHook
    unzip
  ];

  buildInputs = [
    nccl
    stdenv.cc.cc.lib
  ];

  autoPatchelfFlags = [ "--keep-libc" ];

  # Provided by the driver at runtime.
  autoPatchelfIgnoreMissingDeps = [ "libcuda.so.1" ];

  installPhase = ''
    runHook preInstall

    unzip -q "$src" \
      'nccl/ep/lib/cu${cudaMajorVersion}/libnccl_ep.so.0' \
      'nccl_extensions-*.dist-info/licenses/*' \
      -d unpacked

    mkdir -p "$out/lib" "$out/share/licenses/nccl-ep"
    cp unpacked/nccl/ep/lib/cu${cudaMajorVersion}/libnccl_ep.so.0 "$out/lib/"
    cp unpacked/nccl_extensions-*.dist-info/licenses/* "$out/share/licenses/nccl-ep/"

    runHook postInstall
  '';

  meta = {
    description = "NVIDIA NCCL EP library from the NCCL extensions";
    homepage = "https://github.com/NVIDIA/nccl-extensions";
    license = lib.licenses.asl20;
    platforms = [
      "aarch64-linux"
      "x86_64-linux"
    ];
    sourceProvenance = [ lib.sourceTypes.binaryNativeCode ];
  };
}
