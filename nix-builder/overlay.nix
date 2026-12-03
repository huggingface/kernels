final: prev:
{
  # Local packages/hooks.
  kernel-builder = final.callPackage ./pkgs/kernel-builder { };

  kernel-tool = final.callPackage ./pkgs/kernel-tool { };

  kernel-port = final.callPackage ./pkgs/kernel-port { };

  cmakeNvccThreadsHook = final.callPackage ./pkgs/cmake-nvcc-threads-hook { };

  hipccThreadsHook = final.callPackage ./pkgs/hipcc-threads-hook { };

  hip-parallel-driver = final.callPackage ./pkgs/hip-parallel-driver { };

  fetchFromHuggingFace = final.callPackage ./pkgs/fetch-from-huggingface { };

  fetchKernelDeps = final.callPackage ./pkgs/fetch-kernel-deps { };

  generate-symbols = final.python3.pkgs.callPackage ./pkgs/generate-symbols { };

  generate-symbols-hook = final.callPackage ./pkgs/generate-symbols/hook.nix { };

  get-kernel-check = final.callPackage ./pkgs/get-kernel-check { };

  hash-kernel-hook = final.callPackage ./pkgs/hash-kernel-hook { };

  hash-rust = final.callPackage ./pkgs/hash-rust { };

  kernel-layout-check = final.callPackage ./pkgs/kernel-layout-check { };

  # The same Cargo.lock is used by kernel-builder and the kernels Python
  # package. Evaluate Cargo.lock only once and use it in both packages.
  kernelsCargoDeps = final.rustPlatform.importCargoLock {
    lockFile = ../Cargo.lock;
    outputHashes = {
      "hf-hub-1.1.0" = "sha256-PhF4kLJNnaqoVDNfR1ziafBYPVI7912/H4St0qon0IM=";
    };
  };

  # cuda-oxide toolchain and codegen backend for Rust CUDA kernels.
  cuda-oxide = final.callPackage ./pkgs/cuda-oxide { };

  lock-kernel-deps = final.callPackage ./pkgs/lock-kernel-deps { };

  # Make the source for a package from our cargo workspace.
  mkKernelsRustSrc = final.callPackage ./pkgs/mk-kernels-rust-src { };

  mkCudaCompilerCache = final.callPackage ./pkgs/cuda-compiler-cache { };

  nvtx = final.callPackage ./pkgs/nvtx { };

  metal-cpp = final.callPackage ./pkgs/metal-cpp { };

  rewrite-nix-paths-macho = final.callPackage ./pkgs/rewrite-nix-paths-macho { };

  remove-bytecode-hook = final.callPackage ./pkgs/remove-bytecode-hook { };

  strip-rpath-hook = final.callPackage ./pkgs/strip-rpath-hook { };

  zip-build-hook = final.callPackage ./pkgs/zip-build-hook { };

  torch-ops-check = final.callPackage ./pkgs/torch-ops-check { };

  torch-stable-abi-shim = final.callPackage ./pkgs/torch-stable-abi-shim { };

  # nixpkgs overrides

  # pandoc is used by a lot of packages to convert docs. However, evaluating
  # pandoc evaluates a lot of pacakges in the Haskell package set. Avoid this
  # by grabbing a binary for pandoc instead.
  pandoc = final.callPackage ./pkgs/pandoc-bin { };

  libfabric = prev.libfabric.overrideAttrs (
    _: prevAttrs: {
      # Before CUDA 13, cuda_runtime.h needs CRT headers from cuda_nvcc.
      buildInputs =
        prevAttrs.buildInputs
        ++ final.lib.optionals (final.cudaPackages.cudaOlder "13.0") [
          (final.lib.getOutput "include" final.cudaPackages.cuda_nvcc)
        ];
    }
  );

  ruff = prev.ruff.overrideAttrs (
    finalAttrs: prevAttrs: {
      version = "0.15.10";
      src = prev.fetchFromGitHub {
        inherit (prevAttrs.src) owner repo;
        tag = finalAttrs.version;
        hash = "sha256-x+zqgIJATDWimxbh/VGt94HFiUSD4H9QD/49hnHgfuQ=";
      };

      # overrideAttrs works on the mkDerivation, so we cannot override cargoHash.
      cargoDeps = final.rustPlatform.fetchCargoVendor {
        inherit (finalAttrs) src;
        hash = "sha256-EQERi5NSMUK7qfFYWilzhacYlK4ShQl9Koz8t/8I6+U=";
      };
    }
  );

  ucc = prev.ucc.overrideAttrs (
    _: prevAttrs: {
      # Concurrent build flags do not seem to get passed through? So instead, let's
      # add parallelism to building CUDA files.
      preConfigure = prevAttrs.preConfigure + ''
        export NVCC_CFLAGS="--threads $NIX_BUILD_CORES"
      '';
    }
  );

  ucx = prev.ucx.overrideAttrs (
    _: prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [ final.cudaPackages.cuda_nvcc ];
    }
  );

  # Python packages
  pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
    (
      python-self: python-super:
      with python-self;
      let
        triton = callPackage ./pkgs/python-modules/triton { };
        triton-rocm = callPackage ./pkgs/python-modules/triton-rocm { };
        triton-xpu = callPackage ./pkgs/python-modules/triton-xpu { };

        byCudaMajor =
          packages:
          packages."cuda${final.cudaPackages.cudaMajorVersion}"
            or (throw "No package available for CUDA ${final.cudaPackages.cudaMajorVersion}");
      in
      {
        inherit (triton)
          triton_3_6_0
          triton_3_7_0
          triton_3_7_1
          triton_3_8_0
          triton_3_9_0
          ;
        inherit (triton-rocm)
          triton-rocm_3_6_0
          triton-rocm_3_7_0
          triton-rocm_3_7_1
          triton-rocm_3_8_0
          triton-rocm_3_9_0
          ;
        inherit (triton-xpu)
          triton-xpu_3_6_0
          triton-xpu_3_7_0
          triton-xpu_3_7_1
          triton-xpu_3_7_2
          triton-xpu_3_8_0
          triton-xpu_3_9_0
          triton-xpu_3_9_1
          ;

        cuda-bindings = python-self.callPackage ./pkgs/python-modules/cuda-bindings { };

        cuda-pathfinder = python-self.callPackage ./pkgs/python-modules/cuda-pathfinder { };

        cupti-python = python-self.callPackage ./pkgs/python-modules/cupti-python { };

        # Starting with the CUDA 12.8 version, cuda-python is a metapackage
        # that pulls in relevant dependencies. For CUDA 12.6 it is just
        # cuda-bindings.
        cuda-python =
          if final.cudaPackages.cudaMajorMinorVersion == "12.6" then
            python-self.cuda-bindings
          else
            python-self.callPackage ./pkgs/python-modules/cuda-python { };

        huggingface-hub = python-super.huggingface-hub.overridePythonAttrs (prevAttrs: rec {
          version = "1.32.0";
          src = python-super.fetchPypi {
            pname = "huggingface_hub";
            inherit version;
            hash = "sha256-7XCkVJir6GA533wvTl91dd5SS+kI04QOj4KNVSXq/Wo=";
          };
          # Skip tests since they require network access.
          doCheck = false;
        });

        fastapi = python-super.fastapi.overrideAttrs (
          _: prevAttrs: {
            # Gets stuck sometimes, already tested in nixpkgs.
            doInstallCheck = false;
          }
        );

        hf-xet = python-super.hf-xet.overridePythonAttrs (prevAttrs: rec {
          version = "1.6.0";
          src = final.fetchFromGitHub {
            owner = "huggingface";
            repo = "xet-core";
            tag = "v${version}";
            hash = "sha256-SP6Z8iIkrt3FVXxXYdvjeiIAfcrVlfCPQq6C36DfhEM=";
          };
          cargoDeps = final.rustPlatform.fetchCargoVendor {
            inherit (prevAttrs)
              pname
              sourceRoot
              ;
            inherit
              version
              src
              ;
            hash = "sha256-pvtq9mKlmwaqAq281Lin/UgVGcRe2SEvyzCa+xWSwVQ=";
          };
        });

        hipify-torch = python-self.callPackage ./pkgs/python-modules/hipify-torch { };

        helion = python-super.helion.overrideAttrs (
          _: prevAttrs: {
            # nixpkgs marks Helion as broken without CUDA, but it also
            # supports ROCm and XPU through Triton.
            meta = prevAttrs.meta // {
              broken = false;
            };
          }
        );

        jax = python-super.jax.overrideAttrs (
          _: prevAttrs: {
            dontUsePytestCheck = true;
          }
        );

        jax-tvm-ffi = python-self.callPackage ./pkgs/python-modules/jax-tvm-ffi { };

        libtpu = python-self.callPackage ./pkgs/python-modules/libtpu { };

        jupyter-server = python-super.jupyter-server.overrideAttrs (
          _: prevAttrs: {
            # Gets stuck sometimes, already tested in nixpkgs.
            dontUsePytestCheck = true;
          }
        );

        nvidia-cuda-nvdisasm = python-self.callPackage ./pkgs/python-modules/nvidia-cuda-nvdisasm { };

        nvidia-cutlass-dsl = python-self.callPackage ./pkgs/python-modules/nvidia-cutlass-dsl { };

        nvidia-cutlass-dsl-libs = python-self.callPackage ./pkgs/python-modules/nvidia-cutlass-dsl-libs { };

        nvidia-cutlass-dsl-libs-core =
          python-self.callPackage ./pkgs/python-modules/nvidia-cutlass-dsl-libs-core
            { };

        nvidia-cutlass-dsl-libs-cu =
          python-self.callPackage ./pkgs/python-modules/nvidia-cutlass-dsl-libs-cu
            { };

        kernels = callPackage ./pkgs/python-modules/kernels { };

        pyclibrary = python-self.callPackage ./pkgs/python-modules/pyclibrary { };

        # nixpkgs builds MLX without Metal support, use the upstream binaries.
        mlx =
          if final.stdenv.hostPlatform.isDarwin then
            python-self.callPackage ./pkgs/python-modules/mlx-bin { }
          else
            python-super.mlx;

        mkTorch = callPackage ./pkgs/python-modules/torch/binary { };

        opentelemetry-instrumentation-requests =
          python-super.opentelemetry-instrumentation-requests.overrideAttrs
            (
              _: prevAttrs: {
                # Fails on Darwin builder, already tested in nixpkgs.
                dontUsePytestCheck = true;
              }
            );

        pyzes = callPackage ./pkgs/python-modules/pyzes { };

        scipy = python-super.scipy.overrideAttrs (
          _: prevAttrs: {
            # Three tests have a slight deviance.
            doCheck = false;
            doInstallCheck = false;
          }
        );

        torch-bin_2_10 = mkTorch {
          version = "2.10";
          nccl = byCudaMajor {
            cuda12 = final.nccl_2_27_5;
            cuda13 = final.nccl_2_28_9;
          };
          triton-cuda = triton_3_6_0;
          triton-rocm = triton-rocm_3_6_0;
          triton-xpu = triton-xpu_3_6_0;
          xpuPackages = final.xpuPackages_2025_3_1;
        };

        torch-bin_2_11 = mkTorch {
          version = "2.11";
          nccl = byCudaMajor {
            cuda12 = final.nccl_2_28_9;
            cuda13 = final.nccl_2_28_9;
          };
          triton-cuda = triton_3_6_0;
          triton-rocm = triton-rocm_3_6_0;
          triton-xpu = triton-xpu_3_7_0;
          xpuPackages = final.xpuPackages_2025_3_2;
        };

        torch-bin_2_12 = mkTorch {
          version = "2.12";
          nccl = byCudaMajor {
            cuda12 = final.nccl_2_29_3;
            cuda13 = final.nccl_2_29_7;
          };
          triton-cuda = triton_3_7_0;
          triton-rocm = triton-rocm_3_7_0;
          triton-xpu = triton-xpu_3_7_1;
          xpuPackages = final.xpuPackages_2025_3_2;
        };

        torch-bin_2_13 = mkTorch {
          version = "2.13";
          nccl = byCudaMajor {
            cuda12 = final.nccl_2_29_3;
            cuda13 = final.nccl_2_29_7;
          };
          triton-cuda = triton_3_7_1;
          triton-rocm = triton-rocm_3_7_1;
          triton-xpu = triton-xpu_3_7_2;
          xpuPackages = final.xpuPackages_2026_0_0;
        };

        torch-bin_2_14 = mkTorch {
          version = "2.14";
          nccl = byCudaMajor {
            cuda12 = final.nccl_2_29_3;
            cuda13 = final.nccl_2_30_7;
          };
          triton-cuda = triton_3_8_0;
          triton-rocm = triton-rocm_3_8_0;
          triton-xpu = triton-xpu_3_8_0;
          xpuPackages = final.xpuPackages_2026_1_0;
        };

        torch-bin_2_15 = mkTorch {
          version = "2.15";
          nccl = byCudaMajor {
            cuda13 = final.nccl_2_30_7;
          };
          triton-cuda = triton_3_9_0;
          triton-rocm = triton-rocm_3_9_0;
          triton-xpu = triton-xpu_3_9_0;
          xpuPackages = final.xpuPackages_2026_1_2;
        };

        torch-bin_2_16 = mkTorch {
          version = "2.16";
          nccl = byCudaMajor {
            cuda13 = final.nccl_2_32_3;
          };
          nccl-ep = byCudaMajor {
            cuda13 = final.nccl-ep_0_2_0 final.nccl_2_32_3;
          };
          triton-cuda = triton_3_9_0;
          triton-rocm = triton-rocm_3_9_0;
          triton-xpu = triton-xpu_3_9_1;
          xpuPackages = final.xpuPackages_2026_2_0;
        };

        tvm-ffi = callPackage ./pkgs/python-modules/tvm-ffi {
        };
      }
    )
    (import ./pkgs/python-modules/hooks)
  ];

  xpuPackages = final.xpuPackages_2025_3_2;
}
// (import ./pkgs/cutlass { pkgs = final; })
// (import ./pkgs/nccl { inherit (final) callPackage; })
// (import ./pkgs/nccl-ep { inherit (final) callPackage; })
// (
  # libnvshmem builds are very slow. Use binraries instead.
  let
    inherit (prev) lib;
    isCudaPackageSet = name: builtins.match "cudaPackages_[0-9]+_[0-9]+" name != null;
  in
  lib.mapAttrs (
    _: cudaPackages:
    cudaPackages.overrideScope (
      finalScope: _: {
        libnvshmem = finalScope.callPackage ./pkgs/libnvshmem { };
      }
    )
  ) (lib.filterAttrs (name: _: isCudaPackageSet name) prev)
)
// (
  let
    flattenVersion = prev.lib.strings.replaceStrings [ "." ] [ "_" ];
    readPackageMetadata = path: (builtins.fromJSON (builtins.readFile path));
    versions = [
      "2.28"
    ];
    newManyLinuxPackages = final.callPackage ./pkgs/manylinux { };
  in
  builtins.listToAttrs (
    map (version: {
      name = "manylinux_${flattenVersion (prev.lib.versions.majorMinor version)}";
      value = newManyLinuxPackages {
        packageMetadata = readPackageMetadata ./pkgs/manylinux/manylinux-${version}-${prev.stdenv.hostPlatform.uname.processor}-metadata.json;
      };
    }) versions
  )
)
// (import ./pkgs/rocm-packages {
  inherit (final) callPackage;
  inherit (prev) lib;
})
// (import ./pkgs/rocm-packages-old {
  inherit (final) callPackage;
  inherit (prev) lib;
})
// (import ./pkgs/xpu-packages {
  inherit (final) callPackage;
  inherit (prev) lib;
})
