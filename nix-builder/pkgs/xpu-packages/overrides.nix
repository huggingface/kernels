let
  applyOverrides =
    overrides: final: prev:
    prev.lib.mapAttrs (name: value: prev.${name}.overrideAttrs (final.callPackage value { })) (
      # Only use overrides for packages that are in this package set.
      prev.lib.filterAttrs (name: _: prev ? ${name}) overrides
    );
in
applyOverrides {
  intel-oneapi-ccl =
    {
      lib,
      intel-oneapi-compiler-dpcpp-cpp-runtime,
      intel-oneapi-compiler-shared-runtime,
      intel-oneapi-openmp,

      # mpi is replaced by libfabric in oneAPI 2026.2, use the package
      # that is available in the set.
      intel-oneapi-libfabric ? null,
      intel-oneapi-mpi ? null,
    }:
    prevAttrs: {
      buildInputs =
        prevAttrs.buildInputs
        ++ [
          intel-oneapi-compiler-dpcpp-cpp-runtime
          intel-oneapi-compiler-shared-runtime
          intel-oneapi-openmp
        ]
        ++ lib.optional (intel-oneapi-libfabric != null) intel-oneapi-libfabric
        ++ lib.optional (intel-oneapi-mpi != null) intel-oneapi-mpi;
    };

  intel-oneapi-compiler-dpcpp-cpp-runtime =
    { intel-oneapi-compiler-shared-runtime, intel-oneapi-umf }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-compiler-shared-runtime
        intel-oneapi-umf
      ];
    };

  intel-oneapi-compiler-shared-common =
    { intel-oneapi-openmp }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-openmp
      ];
    };

  intel-oneapi-dpcpp-cpp =
    { intel-oneapi-openmp }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-openmp
      ];
    };

  intel-oneapi-libfabric =
    {
      numactl,
      rdma-core,
      stdenv,
      ucx,
      util-linux,
    }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        numactl
        rdma-core
        stdenv.cc.cc.lib
        ucx
        util-linux
      ];
    };

  intel-oneapi-mkl-core =
    {
      lib,
      intel-oneapi-openmp,
      intel-oneapi-compiler-shared-runtime,
      intel-oneapi-mpi ? null,
    }:
    prevAttrs:
    {
      buildInputs =
        prevAttrs.buildInputs
        ++ [
          intel-oneapi-openmp
          intel-oneapi-compiler-shared-runtime
        ]
        ++ lib.optional (intel-oneapi-mpi != null) intel-oneapi-mpi;
    }
    // lib.optionalAttrs (intel-oneapi-mpi == null) {
      # Remove benchmark tools that we do not need and would otherwise require
      # linking against MPI.
      preFixup = (prevAttrs.preFixup or "") + ''
        rm -rf "$out/share/mkl/benchmarks"
      '';
    };

  intel-oneapi-mkl-sycl-blas =
    { intel-oneapi-compiler-dpcpp-cpp-runtime }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-compiler-dpcpp-cpp-runtime
      ];
    };

  intel-oneapi-mkl-sycl-dft =
    { intel-oneapi-compiler-dpcpp-cpp-runtime }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-compiler-dpcpp-cpp-runtime
      ];
    };

  intel-oneapi-mkl-sycl-lapack =
    { intel-oneapi-compiler-dpcpp-cpp-runtime, intel-oneapi-mkl-sycl-blas }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-compiler-dpcpp-cpp-runtime
        intel-oneapi-mkl-sycl-blas
      ];
    };

  intel-oneapi-mkl-sycl-sparse =
    { intel-oneapi-mkl-sycl-blas }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-mkl-sycl-blas
      ];
    };

  intel-oneapi-mpi =
    {
      autoAddDriverRunpath,
      intel-oneapi-openmp,
      libpsm2,
      numactl,
      rdma-core,
      ucx,
      util-linux,
    }:
    prevAttrs: {
      nativeBuildInputs = prevAttrs.nativeBuildInputs ++ [ autoAddDriverRunpath ];
      buildInputs = prevAttrs.buildInputs ++ [
        intel-oneapi-openmp
        libpsm2
        numactl
        rdma-core
        ucx
        util-linux
      ];

      autoPatchelfIgnoreMissingDeps = prevAttrs.autoPatchelfIgnoreMissingDeps ++ [
        "libcuda.so.1"
      ];
    };

  intel-oneapi-openmp =
    {
      elfutils,
      intel-oneapi-compiler-dpcpp-cpp-runtime,
      intel-oneapi-compiler-shared-runtime,
      intel-oneapi-umf,
      libffi,
    }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        elfutils
        intel-oneapi-compiler-dpcpp-cpp-runtime
        intel-oneapi-compiler-shared-runtime
        intel-oneapi-umf
        libffi
      ];
    };

  intel-oneapi-compiler-shared-runtime =
    { intel-oneapi-openmp, intel-oneapi-tbb }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [
        #intel-oneapi-openmp
        intel-oneapi-tbb
      ];

      autoPatchelfIgnoreMissingDeps = prevAttrs.autoPatchelfIgnoreMissingDeps ++ [
        "libonnxruntime.1.12.22.721.so"
      ];
    };

  intel-pti =
    { intel-oneapi-compiler-shared-runtime }:
    prevAttrs: {
      buildInputs = prevAttrs.buildInputs ++ [ intel-oneapi-compiler-shared-runtime ];
      postInstall = (prevAttrs.postInstall or "") + ''
        if [ ! -f "$out/lib/libpti_view.so" ]; then
          versioned_pti_view=$(ls "$out/lib"/libpti_view.so.* 2>/dev/null | head -n1)
          if [ -n "$versioned_pti_view" ]; then
            ln -sf "$(basename "$versioned_pti_view")" "$out/lib/libpti_view.so"
          else
            >&2 echo "Cannot find (versioned) libpti_view.so"
            exit 1
          fi
        fi
      '';
    };
}
