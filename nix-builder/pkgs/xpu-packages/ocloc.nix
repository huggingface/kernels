{
  lib,
  stdenv,
  fetchurl,
  dpkg,
  autoPatchelfHook,
  ocloc,
  zlib,
  zstd,
}:

stdenv.mkDerivation (finalAttrs: {
  pname = "ocloc";
  version = "26.44";

  srcs = [
    (fetchurl {
      url = "https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-ocloc_26.44.40734.8-0_amd64.deb";
      hash = "sha256-/HO2difIVoLC+cRyZvMP4gkigBpl5i+GOSOvB/1nYX4=";
    })
    (fetchurl {
      url = "https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb";
      hash = "sha256-VSkW93HY7GmgToj3xadg8pycsjAtv3IeveIUTq6UgX8=";
    })
    (fetchurl {
      url = "https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb";
      hash = "sha256-rsCb8uHzD2v7eVl6QrP32ZNcWDXFz7+GPyjO/0j8iNY=";
    })
    (fetchurl {
      url = "https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-opencl-icd_26.44.40734.8-0_amd64.deb";
      hash = "sha256-nVSiOVfLaVqWAtOJ5w0SSzc0MxpzLn4gB0u2iU4iHSI=";
    })
    (fetchurl {
      url = "https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb";
      hash = "sha256-BT/OrbhKHS+aMKDRvJsWQks/GpDMSZAPzYCq3PJcik0=";
    })
    (fetchurl {
      url = "https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libze-intel-gpu1_26.44.40734.8-0_amd64.deb";
      hash = "sha256-ngozX/7ubTiXSyddB07yqVxI3d29UHr4EEGIVyeOgUI=";
    })
  ];
  dontStrip = true;

  nativeBuildInputs = [
    dpkg
    autoPatchelfHook
  ];

  buildInputs = [
    stdenv.cc.cc.lib
    zlib
    zstd
  ];

  unpackPhase = ''
    for src in $srcs; do
      dpkg-deb -x "$src" .
    done
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out/bin $out/lib
    find . -name 'ocloc*' -exec cp {} $out/bin/ \;
    find . -name '*.so*' -exec cp {} $out/lib/ \;
    mv $out/bin/ocloc-${finalAttrs.version}* $out/bin/ocloc
    runHook postInstall
  '';

  # Some libraries like libigc.so are dlopen'ed from other shared
  # libraries in the package. So we need to add the library path
  # to RPATH. Ideally we'd want to use
  #
  # runtimeDependencies = [ (placeholder "out") ];
  #
  # But it only adds the dependency to binaries, not shared
  # libraries, so we hack around it here.
  doInstallCheck = true;
  preInstallCheck = ''
    patchelf --add-rpath ${placeholder "out"}/lib $out/lib/*.so*
  '';

  meta = with lib; {
    description = "Intel OpenCL Offline Compiler";
    homepage = "https://github.com/intel/compute-runtime";
    platforms = platforms.linux;
    license = licenses.mit;
    sourceProvenance = with sourceTypes; [ binaryNativeCode ];
  };
})
