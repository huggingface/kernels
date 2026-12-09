{
  cudaSupport ? torch.cudaSupport,
  rocmSupport ? torch.rocmSupport,
  xpuSupport ? torch.xpuSupport,

  lib,
  pkgs,
  stdenv,
  writeShellScript,
  writeText,

  # Native build inputs
  coreutils,
  kernel-tool,
  cargo,
  cmake,
  cmakeNvccThreadsHook,
  hipccThreadsHook,
  cuda-oxide,
  cuda_nvcc,
  generate-symbols-hook,
  get-kernel-check,
  hash-kernel-hook,
  kernel-layout-check,
  ninja,
  nix-ninja,
  nixVersions,
  patchelf,
  python3,
  remove-bytecode-hook,
  strip-rpath-hook,
  zip-build-hook,
  rustc,
  rustPlatform,
  torch-ops-check,
  writeScriptBin,

  # Framework packages
  cudaPackages,
  rocmPackages,
  xpuPackages,

  # Build inputs
  apple-sdk_26,
  clr,
  oneapi-torch-dev,
  onednn-xpu,
  torch,
  overrideTorch,
}:

{
  buildConfig,

  # Whether to do ABI checks.
  doAbiCheck ? true,

  # Whether to run get-kernel-check.
  doGetKernelCheck ? true,

  # Whether to check the kernel after build.
  doKernelBuildCheck ? true,

  # Build layout of the kernel: `files` or `zip`.
  buildLayout ? "files",

  kernelName,

  # Extra dependencies (such as CUTLASS).
  extraDeps ? [ ],

  # Path to the `Cargo.lock` of the kernel's Rust crates, or `null` when
  # the build has no Rust kernels.
  cargoLock ? null,

  # Fixed-output hashes for Git dependencies in Cargo.lock.
  rustGitHashes ? { },

  # Whether the Rust kernels are built with the cuda-oxide codegen backend.
  cudaOxide ? false,

  hipccThreads,
  nvccThreads,

  # Dependencies on other kernels. Path to a JSON file that maps
  # kernel dependencies to output paths.
  kernelDeps,

  # A stringly-typed list of Python dependencies. Ideally we'd take a
  # list of derivations, but we also need to write the dependencies to
  # the output.
  pythonDeps,

  backendPythonDeps,

  # Wheter to strip rpath for non-nix use.
  stripRPath ? false,

  # The variant that the build is expected to produce.
  variant,

  # Revision to bake into the ops name.
  rev,

  # Git provenance of the kernel source and `kernel-builder`, recorded in the
  # build metadata: `{ kernel = { sha; dirty; } or null; builder = { sha; dirty; } or null; }`,
  # or `null` when unknown.
  provenance,

  # Compile incrementally with nix-ninja (experimental).
  useNixNinja ? false,

  src,
}:

# Extra validation - the environment should correspind to the build config.
assert (buildConfig ? cudaVersion) -> cudaSupport;
assert (buildConfig ? rocmVersion) -> rocmSupport;
assert (buildConfig ? xpuVersion) -> xpuSupport;
assert (buildConfig.metal or false) -> stdenv.hostPlatform.isDarwin;

let
  inherit
    (import ../../python-deps.nix {
      inherit
        lib
        python3
        # Kernel Python dependencies may require Torch, so we need to ensure
        # that a Torch is used that is compatible with the backend this kernel
        # is built for.
        overrideTorch
        ;
    })
    resolvePythonDeps
    resolveBackendPythonDeps
    ;

  dependencies =
    resolvePythonDeps pythonDeps
    ++ resolveBackendPythonDeps buildConfig.backend backendPythonDeps
    ++ [
      python3.pkgs.tvm-ffi
    ];

  moduleName = builtins.replaceStrings [ "-" ] [ "_" ] kernelName;

  # On Darwin, we need the host's xcrun for `xcrun metal` to compile Metal shaders.
  # It's not supported by the nixpkgs shim.
  xcrunHost = writeScriptBin "xcrunHost" ''
    # Use system SDK for Metal files.
    unset DEVELOPER_DIR
    /usr/bin/xcrun $@
  '';

  metalSupport = buildConfig.metal or false;

  rustSupport = cargoLock != null;

  cudaOxideSupport = rustSupport && cudaSupport && cudaOxide;

  nixNinjaSupported = stdenv.hostPlatform.isLinux && !xpuSupport && !metalSupport && !rustSupport;

  buildWithNixNinja = useNixNinja && nixNinjaSupported;

  # Tools (and their hooks) that are required to compile for the backend.
  # These are also the only native build inputs (besides CMake) that nix-ninja
  # needs.
  backendBuildTools =
    lib.optionals cudaSupport [
      cmakeNvccThreadsHook
      cuda_nvcc
    ]
    ++ lib.optionals rocmSupport [
      hipccThreadsHook
      clr
    ];

  # Name of the extension library that CMake produces.
  libraryFile = "_${moduleName}_${buildConfig.backend}_${rev}.so";

  mkNixNinjaBuild = import ../nix-ninja-build.nix {
    inherit
      stdenv
      writeShellScript
      cmake
      coreutils
      ninja
      patchelf
      nix-ninja
      ;

    # The daemon needs to be Nix 2.36 or later (`builder-rpc-v0`). Pin the
    # series, so that a nixpkgs update does not move us to another release.
    nix = nixVersions.nix_2_36;
  };

  # cuda-bindings runs bindgen against a single CUDA include directory that
  # must provide both `cuda.h` and `curand.h` (and include crt headers).
  rustCudaToolkit = pkgs.symlinkJoin {
    name = "rust-cuda-toolkit";
    paths = with cudaPackages; [
      (lib.getInclude cuda_crt)
      (lib.getInclude cuda_cudart)
      (lib.getInclude libcurand)
    ];
  };

  # rpaths are stripped from kernels to make them portable, but that
  # also means that in a Nix environment the CUDA/ROCm/oneAPI dependencies
  # cannot be located anymore, so pass them to hooks that load the kernel.
  libraryPath = lib.makeLibraryPath (
    map lib.getLib (
      lib.optionals cudaSupport (
        with cudaPackages;
        [
          cuda_cudart
          libcublas
          libcusolver
          libcusparse
        ]
      )
      ++ lib.optionals rocmSupport [ clr ]
      ++ lib.optionals xpuSupport (
        with xpuPackages;
        [
          intel-oneapi-compiler-dpcpp-cpp-runtime
          intel-oneapi-compiler-shared-runtime
        ]
      )
    )
  );

in

stdenv.mkDerivation (
  prevAttrs:
  let
    # Stage one of a nix-ninja build: compile the extension library.
    nixNinjaBuild = mkNixNinjaBuild (
      {
        name = "${kernelName}-tvm-ffi-ext-nix-ninja";
        inherit (prevAttrs)
          src
          buildInputs
          cmakeFlags
          env
          hipccThreads
          nvccThreads
          ;
        nativeBuildInputs = backendBuildTools;
        target = libraryFile;
        dontSetupCUDAToolkitCompilers = true;
      }
      // lib.optionalAttrs (cudaSupport || rocmSupport) {
        # Upper bound of the number of compiler threads.
        NIX_NINJA_THREADS_MAX = toString (
          if cudaSupport then prevAttrs.nvccThreads else prevAttrs.hipccThreads
        );
        passthroughEnv = [
          "NIX_NINJA_THREADS_MAX"
        ]
        ++ lib.optionals rocmSupport [
          "HIP_PATH"
          "HIP_PLATFORM"
          "HIP_DEVICE_LIB_PATH"
          "HIP_CLANG_PATH"
          "HSA_PATH"
        ];
        taskPrelude = ''
          threads="$NIX_NINJA_THREADS_MAX"
          if [ "''${NIX_BUILD_CORES:-0}" -gt 0 ] && [ "$NIX_BUILD_CORES" -lt "$threads" ]; then
            threads="$NIX_BUILD_CORES"
          fi
        ''
        + (
          if cudaSupport then
            ''
              export NVCC_APPEND_FLAGS="--threads=$threads"
            ''
          else
            ''
              export HIPCC_THREADS="$threads"
            ''
        );
      }
    );
  in
  {
    name = "${kernelName}-tvm-ffi-ext";

    inherit
      buildLayout
      doAbiCheck
      doKernelBuildCheck
      hipccThreads
      kernelDeps
      moduleName
      nvccThreads
      ;

    provenance = pkgs.writeText "provenance.json" (builtins.toJSON provenance);

    framework = "tvm-ffi";

    # We run kernel-builder here rather than patchPhase or preConfigure,
    # so that external users of `src` get the source tree with the files
    # generated by kernel-builder.
    src = pkgs.runCommand "source" { } ''
      mkdir -p $out
      cp -r --no-preserve=mode ${src}/* $out/
      ${pkgs.kernel-builder}/bin/kernel-builder create-pyproject \
        --unique-id ${rev} $out
    '';

    preConfigure =
      # This is a workaround for https://openradar.appspot.com/FB20389216 - even
      # if the user downloaded the Metal toolchain, the mapping is not set up
      # for the Nix build users. To make things worse, we cannot set up a mapping
      # because the Nix build users do not have a writable home directory and
      # showComponent/downloadComponent do not respect the HOME variable. So
      # instead, we'll use showComponent (which will emit a lot of warnings due
      # to the above) to grab the path of the Metal toolchain.
      lib.optionalString metalSupport ''
        METAL_PATH=$(${xcrunHost}/bin/xcrunHost xcodebuild -showComponent MetalToolchain 2> /dev/null | sed -rn "s/Toolchain Search Path: (.*)/\1/p")
        if [ ! -d "$METAL_PATH" ]; then
          >&2 echo "Cannot find Metal toolchain, use: xcodebuild -downloadComponent MetalToolchain"
          exit 1
        fi

        cmakeFlagsArray+=("-DMETAL_TOOLCHAIN=$METAL_PATH/Metal.xctoolchain")
      '';

    # hipify copies files, but its target is run in the CMake build and install
    # phases. Since some of the files come from the Nix store, this fails the
    # second time around.
    preInstall = ''
      chmod -R u+w .
    '';

    nativeBuildInputs = [
      cmake
      zip-build-hook
      hash-kernel-hook
      ninja
      kernel-tool
      kernel-layout-check
      remove-bytecode-hook
      torch-ops-check
    ]
    ++ lib.optionals doGetKernelCheck [
      (get-kernel-check.override {
        python3 = python3.withPackages (ps: dependencies);
        kernels = python3.pkgs.kernels.override { withTorch = false; };
        inherit libraryPath;
      })
      (generate-symbols-hook.override {
        python3 = python3.withPackages (ps: dependencies);
        kernels = python3.pkgs.kernels.override { withTorch = false; };
        inherit libraryPath;
      })
    ]
    ++ lib.optionals cudaSupport [
      cmakeNvccThreadsHook
      cuda_nvcc
    ]
    ++ lib.optionals rocmSupport [
      hipccThreadsHook
      clr
    ]
    ++ lib.optionals xpuSupport ([
      xpuPackages.ocloc
      oneapi-torch-dev
    ])
    ++ lib.optionals stripRPath [
      strip-rpath-hook
    ]
    ++ lib.optionals rustSupport [
      rustPlatform.cargoSetupHook
    ]
    ++ lib.optionals (rustSupport && !cudaOxideSupport) [
      cargo
      rustc
    ]
    # Rust CUDA kernels are built with cuda-oxide and its matching rustc.
    ++ lib.optionals cudaOxideSupport [
      cuda-oxide.toolchain
    ]
    # libclang for the cuda-bindings build script (cuda-oxide and cuTile).
    ++ lib.optionals (rustSupport && cudaSupport) [
      rustPlatform.bindgenHook
    ];

    buildInputs = [
      python3.pkgs.tvm-ffi
    ]
    ++ lib.optionals cudaSupport (
      with cudaPackages;
      [
        cuda_cudart

        # Make dependent on build configuration dependencies once
        # the Torch dependency is gone.
        cccl
        libcublas
        libcusolver
        libcusparse
      ]
    )
    ++ lib.optionals rocmSupport (
      with rocmPackages;
      if theRock then
        [
          amdrocm-ccl-devel
          amdrocm-hipblas-common-devel
        ]
      else
        [
          hipcub-devel
          hipsparselt
          rocprim-devel
          rocthrust-devel
          rocshmem-devel
          rocwmma-devel
        ]
    )
    ++ lib.optionals xpuSupport ([
      oneapi-torch-dev
      onednn-xpu
    ])
    ++ lib.optionals stdenv.hostPlatform.isDarwin [
      apple-sdk_26
    ]
    ++ extraDeps;

    env = {
      inherit variant;
    }
    // lib.optionalAttrs cudaSupport {
      CUDAToolkit_ROOT = "${lib.getDev cudaPackages.cuda_nvcc}";
    }
    // lib.optionalAttrs (rustSupport && cudaSupport) {
      CUDA_TOOLKIT_PATH = "${rustCudaToolkit}";
    }
    // lib.optionalAttrs xpuSupport {
      MKLROOT = oneapi-torch-dev;
      SYCL_ROOT = oneapi-torch-dev;
    }
    // lib.optionalAttrs stdenv.hostPlatform.isDarwin {
      # Without LANG set, libintl queries CoreFoundation for the preferred
      # languages, which intermittendly segfaults the build sandbox.
      LANG = "C";
    };

    # If we use the default setup, CMAKE_CUDA_HOST_COMPILER gets set to nixpkgs g++.
    dontSetupCUDAToolkitCompilers = true;

    cmakeFlags = [
      (lib.cmakeBool "BUILD_ALL_SUPPORTED_ARCHS" true)
      (lib.cmakeFeature "Python_EXECUTABLE" "${
        python3.withPackages (
          ps:
          with ps;
          [
            tvm-ffi
            typing-extensions
          ]
          ++ lib.optionals rocmSupport [ hipify-torch ]
        )
      }/bin/python")
      # Fix: file RPATH_CHANGE could not write new RPATH, we are rewriting
      # rpaths anyway.
      (lib.cmakeBool "CMAKE_SKIP_RPATH" true)
    ]
    ++ lib.optionals cudaSupport [
      (lib.cmakeFeature "CMAKE_CUDA_HOST_COMPILER" "${stdenv.cc}/bin/g++")
      (lib.cmakeFeature "GPU_LANG" "CUDA")
    ]
    ++ lib.optionals cudaOxideSupport [
      (lib.cmakeFeature "CUDA_OXIDE_BACKEND" "${cuda-oxide.backend}/lib/librustc_codegen_cuda.so")
    ]
    ++ lib.optionals rocmSupport [
      # Ensure sure that we use HIP from our CLR override and not HIP from
      # the symlink-joined ROCm toolkit.
      (lib.cmakeFeature "CMAKE_HIP_COMPILER_ROCM_ROOT" "${clr}")
      (lib.cmakeFeature "HIP_ROOT_DIR" "${clr}")
      (lib.cmakeFeature "GPU_LANG" "HIP")
    ]
    ++ lib.optionals metalSupport [
      # Use host compiler for Metal. Not included in the redistributable SDK.
      # Re-enable when the issue mentioned in preConfigure is solved.
      #(lib.cmakeFeature "METAL_COMPILER" "${xcrunHost}/bin/xcrunHost")
    ]
    ++ lib.optionals xpuSupport [
      (lib.cmakeFeature "GPU_LANG" "SYCL")
    ];

    postInstall = ''
      rm -rf $out/_${moduleName}_*_${rev}
    '';

    doInstallCheck = true;

    # We need access to the host system on Darwin for the Metal compiler.
    __noChroot = metalSupport;

    passthru = {
      inherit dependencies;
      inherit (python3.pkgs.tvm-ffi) variant;
      archVariant = python3.pkgs.tvm-ffi.variant;
    }
    // lib.optionalAttrs (rustSupport && cudaSupport) {
      inherit rustCudaToolkit;
    };
  }
  // lib.optionalAttrs rustSupport {
    cargoDeps = rustPlatform.importCargoLock {
      lockFile = cargoLock;
      outputHashes = rustGitHashes;
    };
  }
  // lib.optionalAttrs buildWithNixNinja {
    # Stage two of a nix-ninja build: instead of compiling, install the library
    # that nix-ninja built. CMake only copies the library (and the other files)
    # to the output with `--install`, it does not rebuild anything.
    dontUseNinjaBuild = true;
    dontUseNinjaInstall = true;

    buildPhase = ''
      runHook preBuild
      cp ${nixNinjaBuild.target}/${libraryFile} .
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      cmake --install .
      runHook postInstall
    '';
  }
)
