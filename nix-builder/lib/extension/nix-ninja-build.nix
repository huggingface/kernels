# Build a CMake target incrementally with nix-ninja (experimental).
#
# This is derived from `mkCMakePackage`:
#
# https://github.com/jdmanring/nix-ninja/blob/main/modules/flake/pkgs/mkCMakePackage/default.nix
#
# - It uses a stdenv that we pass, so that we can use our manylinux
#   environment.
# - `cmakeFlags` are merged with the flags that make CMake use nix-ninja.
# - Fixup is disabled, since the output of this derivation is a placeholder.
#   The real build outputs are produced by the derivations that nix-ninja
#   creates.
#
#
# The result is a derivation with a `target` attribute. This is a handle for
# the file (`target`) that nix-ninja builds. nix-ninja creates a derivation per
# translation unit, so a change to a source file only rebuilds the object file
# for that source file and the link step.
#
# Using this requires Nix 2.36 or later with the `ca-derivations`,
# `dynamic-derivations` and `recursive-nix` experimental features.
#
# The original `mkCMakePackage` is part of nix-ninja, which is distributed under
# the MIT License:
#
#   Copyright (c) 2025 PDT Partners, LLC.
#   Copyright (c) 2026 James Manring.
{
  stdenv,
  writeShellScript,
  cmake,
  coreutils,
  ninja,
  patchelf,

  # The Nix that is available in the build (the daemon is the Nix on the host).
  nix,

  # Provides `nix-ninja` and `nix-ninja-task`.
  nix-ninja,
}:

{
  name,
  src,

  # Name of the file to build, as it is known to Ninja (not the CMake target).
  target,

  nativeBuildInputs ? [ ],
  cmakeFlags ? [ ],

  # Shell script that is sourced in every task right before running the main
  # task command. Here we can compute things that must not become part of the
  # task derivation (such as the number of compiler threads), to avoid
  # unnecessary cache invalidation.
  taskPrelude ? null,

  # Names of environment variables of this build that are passed on to the
  # tasks, so that the prelude and the tools can use them.
  passthroughEnv ? [ ],
  ...
}@args:

let
  normalizedTarget = builtins.replaceStrings [ "/" ] [ "-" ] target;

  # CMake's configure-time try-compiles (cmTC_* targets) must run under
  # real ninja: nix-ninja in NIX_NINJA_DRV mode submits the outer output, and
  # a second submission from a probe is refused as a duplicate. Dispatch probe
  # targets to ninja and everything else to nix-ninja.
  dispatchNinja = writeShellScript "nn-cmake-dispatch" ''
    for a in "$@"; do
      case "$a" in
        cmTC_*) exec ${ninja}/bin/ninja "$@" ;;
      esac
    done
    exec ${nix-ninja}/bin/nix-ninja --system ${stdenv.hostPlatform.system} "$@"
  '';

  ninjaDrv = stdenv.mkDerivation (
    builtins.removeAttrs args [
      "target"
      "taskPrelude"
      "passthroughEnv"
    ]
    // (
      if taskPrelude == null then
        { }
      else
        { NIX_NINJA_TASK_PRELUDE = "${writeShellScript "nix-ninja-task-prelude" taskPrelude}"; }
    )
    // {
      NIX_NINJA_PASSTHROUGH_ENV = builtins.concatStringsSep " " passthroughEnv;
    }
    // {
      name = "${name}.drv";

      # stdenv's genericBuild assumes `out` is set, but nix-ninja's builder
      # protocol leaves it unset.
      out = "/nonexistent";

      nativeBuildInputs = [
        cmake
        coreutils
        ninja
        nix
        nix-ninja
        patchelf
      ]
      ++ nativeBuildInputs;

      requiredSystemFeatures = [ "builder-rpc-v0" ];

      cmakeFlags = [
        "-GNinja"
        "-DCMAKE_MAKE_PROGRAM=${dispatchNinja}"
      ]
      ++ cmakeFlags;

      # Real ninja is only present for the try-compile dispatch, don't let
      # its setup hook take over the phases.
      dontUseNinjaBuild = true;
      dontUseNinjaInstall = true;
      dontUseNinjaCheck = true;

      preConfigure = (args.preConfigure or "") + ''
        export NIX_NINJA_DRV="true"
        export NINJA="${nix-ninja}/bin/nix-ninja"
        export NIX_CONFIG="extra-experimental-features = nix-command ca-derivations dynamic-derivations"
      '';

      buildPhase = ''
        runHook preBuild
        nix-ninja --system ${stdenv.hostPlatform.system} ${target}
        runHook postBuild
      '';

      # The output is a placeholder. Fixup hooks (e.g. from CUDA packages)
      # fail on it.
      dontFixup = true;

      # stdenv adds a -rpath with a self reference, but self references are
      # not allowed by text outputs.
      NIX_NO_SELF_RPATH = true;

      __contentAddressed = true;
      outputHashMode = "text";
      outputHashAlgo = "sha256";

      passthru = {
        # Handle for the output that nix-ninja builds for `target`. This is a
        # directory containing the file `target`.
        target = builtins.outputOf ninjaDrv.outPath normalizedTarget;
      };
    }
  );
in
ninjaDrv
