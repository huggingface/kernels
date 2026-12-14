{
  lib,
  pkgs,

  # Build Torch extensions incrementally with nix-ninja (experimental).
  useNixNinja ? false,

  # Every `buildSets` argument is a list of build sets. Each build set is
  # a attrset of the form
  #
  #     {
  #       pkgs = <nixpkgs>;
  #       python3 = <python>;
  #       torch = <torch drv>;
  #       overrideTorch = <pkg -> pkg>;
  #     }
  #
  # `pkgs` can be shared between build sets with different Torch versions
  # and does not provide Torch. Use `torch` and `overrideTorch` for packages
  # from `pkgs.python3.pkgs` that depend on Torch. Avoid `python3` when
  # possible, it uses an overlay that is unique to the build set, so
  # using it increases eval time significantly when using/evaluating
  # multiple buildsets.
  #
  # The Torch derivation is built as-is. So e.g. the ABI version should
  # already be set.
}:

let
  readKernelConfig = import ./kernel-config.nix { inherit lib; };
  supportedCudaCapabilities = builtins.fromJSON (
    builtins.readFile ../../kernel-builder/src/cuda_supported_archs.json
  );
  supportedRocmArchs = builtins.fromJSON (
    builtins.readFile ../../kernel-builder/src/rocm_supported_archs.json
  );
in
rec {
  # Source set function to create a fileset for a path
  mkSourceSet = import ./source-set.nix { inherit lib; };

  # Filter buildsets that are applicable to a given kernel build config.
  #
  # Filtering consists of three steps:
  #
  # 1. Filter out sets that do not correspond to the given constraints
  #    (e.g. CUDA version, Pytorch version).
  # 2. For backends that use the Torch stable ABI, we only need a build set
  #    for the latest Torch for a given backend + backend version combination.
  #    Backends without the stable ABI keep every supported Torch version.
  # 3. When all kernel components are cutile, we only need the oldest CUDA
  #    minor version per CUDA major version.
  filterApplicableBuildSets =
    kernelConfig: buildSets:
    let
      # Step 1: build sets within the given bounds.
      buildSetsWithinBounds =
        let
          maxVersion = a: b: if lib.versionOlder a b then b else a;
          # Additional CUDA requirements:
          # - rust-cuda-oxide requires CUDA 13.0.
          # - cutile requires the tileiras the kernel needs, but at least 13.2.
          minCuda = lib.foldl maxVersion (kernelConfig.toml.general.cuda.minver or "11.8") (
            lib.optionals kernelConfig.usesRustCudaOxide [ "13.0" ]
            ++ lib.optionals kernelConfig.usesRustCutile [
              "13.2"
              kernelConfig.tileirasMinver
            ]
          );
          maxCuda = kernelConfig.toml.general.cuda.maxver or "99.9";
          minTorch = kernelConfig.toml.torch.minver or "2.0";
          maxTorch = kernelConfig.toml.torch.maxver or "99.9";
          # XPU can raise the Torch lower bound for the XPU build sets only.
          minTorchFor =
            backend:
            if backend == "xpu" then
              maxVersion minTorch (kernelConfig.toml.general.xpu.torch-minver or "2.0")
            else
              minTorch;
          versionBetween =
            minver: maxver: ver:
            builtins.compareVersions ver minver >= 0 && builtins.compareVersions ver maxver <= 0;
          supportedBuildSet =
            buildSet:
            let
              backendSupported = kernelConfig.backends.${buildSet.buildConfig.backend};
              frameworkSupported =
                (!kernelConfig.isTvmFfi || (buildSet.buildConfig ? tvmFfiVersion))
                && (!kernelConfig.isMlxNoarch || (buildSet.buildConfig ? mlxVersion));
              cudaVersionSupported =
                buildSet.buildConfig.backend != "cuda"
                || versionBetween minCuda maxCuda buildSet.buildConfig.cudaVersion;
              torchVersionSupported =
                versionBetween (minTorchFor buildSet.buildConfig.backend) maxTorch
                  buildSet.buildConfig.torchVersion;
            in
            backendSupported && cudaVersionSupported && frameworkSupported && torchVersionSupported;
        in
        builtins.filter supportedBuildSet;

      # Step 2: deduplicate build sets by backend + backend version.
      deduplicateForStableAbi =
        buildSets:
        let
          backendKey =
            buildSet:
            let
              inherit (buildSet) buildConfig;
              computeVersion =
                if buildConfig ? cudaVersion then
                  buildConfig.cudaVersion
                else if buildConfig ? rocmVersion then
                  buildConfig.rocmVersion
                else if buildConfig ? xpuVersion then
                  buildConfig.xpuVersion
                else
                  "";
            in
            "${buildConfig.backend}-${computeVersion}";
          grouped = lib.groupBy backendKey buildSets;
          newestPerGroup = lib.mapAttrs (
            _: group:
            lib.head (
              lib.sort (
                a: b: builtins.compareVersions a.buildConfig.torchVersion b.buildConfig.torchVersion > 0
              ) group
            )
          ) grouped;
        in
        builtins.attrValues newestPerGroup;

      # Split up build sets into two:
      #
      # - Right: build sets with Torch versions that can build for the
      #          kernels requested stable ABI version.
      # - Wrong: all other build sets.
      #
      # For instance, if stable-abi = 2.13 for XPU, then all Torch >= 2.13
      # build sets will be in `right` and all Torch < 2.13 build sets will
      # be in `wrong`.
      byStableAbi = lib.partition (
        buildSet:
        kernelConfig.torchCoversStableAbi buildSet.buildConfig.backend buildSet.buildConfig.torchVersion
      ) (buildSetsWithinBounds buildSets);

      # Step 3: cutile kernels are JIT-compiled at runtime, so we do not need
      #         to build for all CUDA versions. Just the lowest version per
      #         major version that is compatible with the tileiras version
      #         requested by the kernel.
      oldestCudaMinorForCutile =
        buildSets:
        let
          byCuda = lib.partition (buildSet: buildSet.buildConfig.backend == "cuda") buildSets;
          groupKey =
            buildSet:
            let
              inherit (buildSet) buildConfig;
            in
            "${buildConfig.system}-${
              buildConfig.tvmFfiVersion or ""
            }-${lib.versions.major buildConfig.cudaVersion}";
          # Groups contain one build set per CUDA version, since tvm-ffi
          # variants must be unique (see `validateUniqueTvmFfiVariants`).
          oldestInGroup =
            group:
            lib.head (
              lib.sort (a: b: lib.versionOlder a.buildConfig.cudaVersion b.buildConfig.cudaVersion) group
            );
        in
        if kernelConfig.cutileOnlyCuda then
          map oldestInGroup (lib.attrValues (lib.groupBy groupKey byCuda.right)) ++ byCuda.wrong
        else
          buildSets;
    in
    oldestCudaMinorForCutile (deduplicateForStableAbi byStableAbi.right ++ byStableAbi.wrong);

  applicableBuildSets =
    { path, buildSets }: filterApplicableBuildSets (readKernelConfig path) buildSets;

  # cuTile JIT-compiles its kernels with `tileiras` on first launch.
  cutileEnv =
    kernelConfig: buildSet:
    lib.optionalAttrs (kernelConfig.usesRustCutile && buildSet.buildConfig.backend == "cuda") {
      CUTILE_TILEIRAS_PATH = "${buildSet.pkgs.cudaPackages.cuda_tileiras}/bin/tileiras";
    };

  # Build a single extension.
  mkExtension =
    {
      buildConfig,
      extension,
      pkgs,
      python3,
      torch,
      overrideTorch,
      bundleBuild,
      variants,
    }:
    {
      kernelConfig,
      path,
      rev,
      doGetKernelCheck,
      stripRPath ? false,
      provenance,
    }:
    let
      inherit (lib) fileset;
      kernels = lib.filterAttrs (_: kernel: buildConfig.backend == kernelConfig.kernelBackend kernel) (
        kernelConfig.toml.kernel or { }
      );
      extraDeps =
        let
          kernelDeps = lib.unique (
            lib.flatten (lib.mapAttrsToList (_: kernel: kernel.depends or [ ]) kernels)
          );
        in
        extension.resolveCppDeps kernelDeps;
      hasRustKernels = lib.any (kernel: kernelConfig.kernelLanguage kernel == "rust") (
        lib.attrValues kernels
      );
      usesCudaOxide = lib.any (kernel: kernel.language == "rust-cuda-oxide") (lib.attrValues kernels);

      # Use the mkSourceSet function to get the source
      src = mkSourceSet path;

      # Set number of threads to the largest number of capabilities.
      listMax = lib.foldl' lib.max 1;
      nvccThreads = listMax (
        lib.mapAttrsToList (
          _: kernel: builtins.length (kernel.cuda-capabilities or supportedCudaCapabilities)
        ) kernelConfig.toml.kernel
      );
      # Same for the number of HIP compiler threads and ROCm architectures.
      hipccThreads = listMax (
        lib.mapAttrsToList (
          _: kernel: builtins.length (kernel.rocm-archs or supportedRocmArchs)
        ) kernelConfig.toml.kernel
      );
      kernelDeps = pkgs.fetchKernelDeps src;
      pythonDeps = (kernelConfig.toml.general.python-depends or [ ]);
      backendPythonDeps =
        lib.attrByPath [ buildConfig.backend "python-depends" ] [ ]
          kernelConfig.toml.general;
    in
    if kernelConfig.isMlxNoarch then
      extension.mkMlxNoArchExtension {
        inherit
          buildConfig
          src
          rev
          doGetKernelCheck
          kernelDeps
          pythonDeps
          backendPythonDeps
          provenance
          ;
        buildLayout = kernelConfig.buildLayout;
        kernelName = kernelConfig.name;
        variant = variants.kernelVariant kernelConfig;
      }
    else if !kernelConfig.kernelBackends.${buildConfig.backend} then
      # No compiled kernel files? Treat it as a noarch package.

      extension.mkTorchNoArchExtension {
        inherit
          buildConfig
          src
          rev
          doGetKernelCheck
          kernelDeps
          pythonDeps
          backendPythonDeps
          provenance
          ;
        buildLayout = kernelConfig.buildLayout;
        kernelName = kernelConfig.name;
        variant = variants.kernelVariant kernelConfig;
      }
    else if kernelConfig.isTvmFfi then
      extension.mkTvmFfiExtension {
        inherit
          buildConfig
          doGetKernelCheck
          extraDeps
          hipccThreads
          nvccThreads
          src
          stripRPath
          rev
          kernelDeps
          pythonDeps
          backendPythonDeps
          provenance
          useNixNinja
          ;

        cargoLock = if hasRustKernels then src + "/Cargo.lock" else null;
        cudaOxide = usesCudaOxide;
        rustGitHashes =
          if hasRustKernels && builtins.pathExists (src + "/rust-git-hashes.json") then
            builtins.fromJSON (builtins.readFile (src + "/rust-git-hashes.json"))
          else
            { };
        buildLayout = kernelConfig.buildLayout;
        kernelName = kernelConfig.name;
        doAbiCheck = true;
        variant = variants.kernelVariant kernelConfig;
      }
    else
      let
        torchStableAbiVersion =
          if kernelConfig.torchCoversStableAbi buildConfig.backend buildConfig.torchVersion then
            kernelConfig.torchStableAbiVersionForBackend buildConfig.backend
          else
            null;
      in
      extension.mkTorchExtension {
        inherit
          buildConfig
          doGetKernelCheck
          extraDeps
          hipccThreads
          nvccThreads
          src
          stripRPath
          rev
          kernelDeps
          pythonDeps
          backendPythonDeps
          provenance
          useNixNinja
          ;

        inherit torchStableAbiVersion;

        buildLayout = kernelConfig.buildLayout;
        kernelName = kernelConfig.name;
        doAbiCheck = true;
        variant = variants.kernelVariant kernelConfig;
      };

  # Build multiple Torch extensions.
  mkDistTorchExtensions =
    {
      path,
      rev,
      doGetKernelCheck,
      bundleOnly,
      buildSets,
      provenance,
    }:
    let
      kernelConfig = readKernelConfig path;
      extensionForTorch =
        { path, rev }:
        buildSet: rec {
          name = buildSet.variants.kernelVariant kernelConfig;
          value = mkExtension buildSet {
            inherit
              path
              kernelConfig
              rev
              doGetKernelCheck
              provenance
              ;
            stripRPath = true;
          };
        };
      applicableBuildSets' =
        if bundleOnly then builtins.filter (buildSet: buildSet.bundleBuild) buildSets else buildSets;
    in
    builtins.listToAttrs (lib.map (extensionForTorch { inherit path rev; }) applicableBuildSets');

  mkExtensionBundle =
    {
      path,
      rev,
      doGetKernelCheck,
      buildSets,
      provenance,
    }:
    let
      extensions = mkDistTorchExtensions {
        inherit
          buildSets
          path
          rev
          doGetKernelCheck
          provenance
          ;
        bundleOnly = true;
      };
      benchmarksPath = path + "/benchmarks";
      hasBenchmarks = builtins.pathExists benchmarksPath;
      benchmarks =
        with lib.fileset;
        toSource {
          root = path;
          fileset = maybeMissing benchmarksPath;
        };
      contents =
        builtins.map (pkg: toString pkg) (builtins.attrValues extensions)
        ++ lib.optionals hasBenchmarks [ (toString benchmarks) ];
    in
    import ./join-paths {
      inherit pkgs contents;
      name = "torch-ext-bundle";
      # Fill card iff we build any variants.
      postInstall = lib.optionalString (buildSets != [ ]) ''
        if [ -f "${path}/CARD.md" ]; then
          ${(builtins.head buildSets).pkgs.kernel-tool}/bin/kernel-tool fill-card ${path} $out/CARD.md
        fi
      '';
    };

  # Get a development shell with the extension in PYTHONPATH. Handy
  # for running tests.
  torchExtensionShells =
    {
      path,
      rev,
      buildSets,
      doGetKernelCheck,
      pythonCheckInputs,
      pythonNativeCheckInputs,
    }:
    let
      kernelConfig = readKernelConfig path;
      repoId = lib.attrByPath [ "toml" "general" "hub" "repo-id" ] null kernelConfig;
      shellForBuildSet =
        { path, rev }:
        buildSet:
        let
          pkgs = buildSet.pkgs;
          rocmSupport = pkgs.config.rocmSupport or false;
          mkShell = pkgs.mkShell.override { inherit (buildSet.extension) stdenv; };
          extension = mkExtension buildSet {
            inherit
              path
              kernelConfig
              rev
              doGetKernelCheck
              ;
            # Dev/test shells do not record build provenance.
            provenance = {
              kernel = null;
              builder = null;
            };
          };
        in
        {
          name = buildSet.variants.kernelArchVariant kernelConfig;
          value = mkShell {
            nativeBuildInputs = pythonNativeCheckInputs buildSet.python3.pkgs;

            env = cutileEnv kernelConfig buildSet;

            buildInputs = [
              (buildSet.python3.withPackages (
                ps:
                with pkgs.python3.pkgs;
                extension.dependencies
                # More expensive override is needed, since we cannot expect
                # the kernel developer to use `overrideTorch`. The same applies
                # to `pythonCheckInputs` below.
                ++ pythonCheckInputs ps
                ++ [
                  buildSet.torch
                  (buildSet.overrideTorch kernels)
                  pytest
                ]
                ++ pythonCheckInputs ps
                ++ lib.optionals kernelConfig.isTvmFfi [
                  # Take JAX from the build set-specific Python set, so that it
                  # uses the NCCL that Torch is pinned to.
                  ps.jax
                  ps.jax-tvm-ffi
                  numpy
                  tvm-ffi
                ]
              ))
            ];
            shellHook = ''
              # This is run from `nix develop`, which provides the existing
              # environment. We clear the LD_LIBRARY_PATH and PYTHONPATH to
              # make testing as pure as possible.
              unset LD_LIBRARY_PATH
              export PYTHONPATH=${extension}/${buildSet.variants.kernelVariant kernelConfig}
            ''
            + ''
              export LOCAL_KERNELS="${repoId}=${extension}"
            '';
          };
        };
    in
    builtins.listToAttrs (lib.map (shellForBuildSet { inherit path rev; }) buildSets);

  # Kernel CI test runners.
  mkCiTests =
    {
      path,
      rev,
      buildSets,
      doGetKernelCheck,
      pythonCheckInputs,
      provenance,
    }:
    let
      kernelConfig = readKernelConfig path;
      repoId = lib.attrByPath [ "hub" "repo-id" ] null kernelConfig.toml.general;
      runnerForBuildSet =
        { path, rev }:
        buildSet:
        let
          pkgs = buildSet.pkgs;
          rocmSupport = pkgs.config.rocmSupport or false;
          mkShell = pkgs.mkShell.override { inherit (buildSet.extension) stdenv; };
          extension = mkExtension buildSet {
            inherit
              path
              kernelConfig
              rev
              doGetKernelCheck
              provenance
              ;
          };
          testPython = buildSet.python3.withPackages (
            ps:
            with pkgs.python3.pkgs;
            extension.dependencies
            ++ [
              buildSet.torch
              (buildSet.overrideTorch kernels)
              pytest
            ]
            ++ pythonCheckInputs ps
          );
        in
        {
          name = buildSet.variants.kernelArchVariant kernelConfig;
          value =
            with pkgs;
            pkgs.writeShellScriptBin "ci-test" ''
              if [ -d ${extension.src}/tests ]; then
                unset LD_LIBRARY_PATH
                ${lib.concatStrings (
                  lib.mapAttrsToList (name: value: "export ${name}=${lib.escapeShellArg value}\n") (
                    cutileEnv kernelConfig buildSet
                  )
                )}
                export PYTHONPATH=${extension}/${buildSet.variants.kernelVariant kernelConfig}
                ${lib.optionalString (repoId != null) ''
                  export LOCAL_KERNELS="${repoId}=${extension}"
                ''}
                # Accept exit code 5: no tests are selected
                ${testPython}/bin/python3 -m pytest ${extension.src}/tests -m kernels_ci -p no:cacheprovider || test $? -eq 5
              fi
            '';
        };
    in
    builtins.listToAttrs (lib.map (runnerForBuildSet { inherit path rev; }) buildSets);

  mkDevShells =
    {
      path,
      rev,
      buildSets,
      doGetKernelCheck,
      pythonCheckInputs,
      pythonNativeCheckInputs,
    }:
    let
      kernelConfig = readKernelConfig path;
      repoId = lib.attrByPath [ "toml" "general" "hub" "repo-id" ] null kernelConfig;
      hasRustKernels = lib.any (kernel: kernelConfig.kernelLanguage kernel == "rust") (
        lib.attrValues (kernelConfig.toml.kernel or { })
      );
      shellForBuildSet =
        buildSet:
        let
          pkgs = buildSet.pkgs;
          rocmSupport = pkgs.config.rocmSupport or false;
          xpuSupport = pkgs.config.xpuSupport or false;
          # Specify the linker explicitly, so that build scripts and compiler
          # macros are linked with the native compiler and not the manylinux
          # linker. Using the manylinux linker will set the rpath of the plugin
          # to manylinux glibc and then tries to dynamically link libpthread
          # from the manylinux glibc against the already loaded native nixpkgs
          # gcc. This should have no ramifications for linkage of the kernel
          # itself, which is not done by Rust.
          rustLinkerEnv = lib.optionalAttrs (hasRustKernels && pkgs.stdenv.hostPlatform.isLinux) {
            "CARGO_TARGET_${pkgs.stdenv.hostPlatform.rust.cargoEnvVarTarget}_LINKER" =
              "${pkgs.buildPackages.stdenv.cc}/bin/cc";
          };
          mkShell = pkgs.mkShell.override { inherit (buildSet.extension) stdenv; };
          extension = mkExtension buildSet {
            inherit
              path
              kernelConfig
              rev
              doGetKernelCheck
              ;
            # Dev/test shells do not record build provenance.
            provenance = {
              kernel = null;
              builder = null;
            };
          };
          rustCudaToolkitEnv = lib.optionalAttrs (extension ? rustCudaToolkit) {
            CUDA_TOOLKIT_PATH = "${extension.rustCudaToolkit}";
          };
          python = (
            buildSet.python3.withPackages (
              ps:
              with pkgs.python3.pkgs;
              extension.dependencies
              ++ pythonCheckInputs ps
              ++ [
                buildSet.torch
                (buildSet.overrideTorch kernels)
                ninja
                pip
                pytest
              ]
              ++ lib.optionals kernelConfig.isTvmFfi [
                # Take JAX from the build set-specific Python set, so that it
                # uses the NCCL that Torch is pinned to.
                ps.jax
                ps.jax-tvm-ffi
                numpy
                tvm-ffi
              ]
            )
          );
        in
        {
          name = buildSet.variants.kernelArchVariant kernelConfig;
          value = mkShell rec {
            nativeBuildInputs =
              with pkgs;
              [
                kernel-builder
                kernel-tool
              ]
              ++ (pythonNativeCheckInputs buildSet.python3.pkgs);
            buildInputs = [ python ];
            inputsFrom = [ extension ];
            env =
              lib.optionalAttrs rocmSupport {
                HIP_PATH = pkgs.rocmPackages.clr;
              }
              // cutileEnv kernelConfig buildSet
              // rustLinkerEnv
              // rustCudaToolkitEnv;

            venvDir = "./.venv";

            # We don't use venvShellHook because we want to use our wrapped
            # Python interpreter.
            shellHook = ''
              if [ -d "${venvDir}" ]; then
                echo "Skipping venv creation, '${venvDir}' already exists"
              else
                echo "Creating new venv environment in path: '${venvDir}'"
                ${python}/bin/python -m venv --system-site-packages "${venvDir}"
              fi
              source "${venvDir}/bin/activate"
              unset LD_LIBRARY_PATH
            ''
            + lib.optionals (repoId != null) ''
              export LOCAL_KERNELS="${repoId}=$(pwd)/build"
            '';
          };
        };
    in
    builtins.listToAttrs (lib.map shellForBuildSet buildSets);
}
