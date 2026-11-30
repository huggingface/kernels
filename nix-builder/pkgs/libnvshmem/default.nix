{
  buildRedist,
  cuda_cudart,
  cudaAtLeast,
  gdrcopy,
  hwloc,
  lib,
  libfabric,
  libpciaccess,
  libxml2_13,
  mpi,
  pmix,
  rdma-core,
  ucx,

  # Only the MPI bootstrap plugin (nvshmem_bootstrap_mpi.so) links against
  # MPI. This plugin is only used when the user explicitly requests MPI
  # support. To avoid long from-source NCCL/ucc builds, we disable MPI
  # linkage by default.
  withMPI ? false,
}:

let
  manifest = lib.importJSON ./redistrib_3.8.0.json;
in
buildRedist {
  redistName = "nvshmem";
  pname = "libnvshmem";
  release = manifest.libnvshmem;

  outputs = [
    "out"
    "samples"
  ];

  buildInputs = [
    cuda_cudart
    hwloc
    libfabric
    pmix
    rdma-core
    ucx
  ]
  ++ lib.optionals withMPI [ mpi ]
  ++ lib.optionals (cudaAtLeast "13.0") [
    libpciaccess
    libxml2_13
  ];

  # Libraries that are dlopened by soname and can therefore not be found by
  # autoPatchelf.
  appendRunpaths = [
    "${lib.getLib rdma-core}/lib"
    "${lib.getLib gdrcopy}/lib"
  ];

  autoPatchelfIgnoreMissingDeps = [
    "libcuda.so.1"
  ]
  ++ lib.optionals (!withMPI) [
    "libmpi.so.40"
    "liboshmem.so.40"
  ];

  allowFHSReferences = true;

  postInstall = ''
    moveToOutput "bin/examples" "''${!outputSamples:?}"
    moveToOutput "bin/perftest" "''${!outputSamples:?}"

    # Bitcode device libraries (~250 MB), only usable with clang. The source
    # build in nixpkgs does not provide them either. Also drop the depfiles.
    rm -v "$out"/lib/*.bc "$out"/lib/*.d
  '';

  meta = {
    description = "Parallel programming interface for NVIDIA GPUs based on OpenSHMEM";
    homepage = "https://developer.nvidia.com/nvshmem";
    license = lib.licenses.nvidiaCudaRedist;
  };
}
