{
  self,
  lib,
  cmake,
  runCommand,
  testers,
  python3,
  stdenv,

  build,
  buildSets,
  fetchFromHuggingFace,
  genKernelFlakeOutputs,
}:

let
  kernelBuildSets = build.applicableBuildSets {
    inherit buildSets;
    path = ../tests/kernels/relu-torch-bounds;
  };

  # The Torch version that `relu-torch-bounds` is bounded to (minver/maxver).
  expectedTorchVersion = "2.13.0";
  kernelBuildSetTorchVersions = lib.unique (map (buildSet: buildSet.torch.version) kernelBuildSets);

  # `general.xpu.torch-minver` must only affect XPU build sets.
  xpuTorchMinver = "2.14";
  xpuMinverBuildSets = build.applicableBuildSets {
    inherit buildSets;
    path = ../tests/kernels/relu-xpu-torch-minver;
  };
  xpuMinverTorchVersions =
    backend:
    lib.unique (
      map (buildSet: buildSet.torch.version) (
        lib.filter (buildSet: buildSet.buildConfig.backend == backend) xpuMinverBuildSets
      )
    );

  # `filterBundle` tests.
  reluBoundsOutputs = genKernelFlakeOutputs {
    inherit self;
    path = ../tests/kernels/relu-torch-bounds;
  };
  inherit (reluBoundsOutputs.lib.${stdenv.hostPlatform.system}) filterBundle;
  incrementalFilterBundle =
    reluBoundsOutputs.lib.${stdenv.hostPlatform.system}.incremental.filterBundle;
  fullBundleDrv = reluBoundsOutputs.packages.${stdenv.hostPlatform.system}.bundle.drvPath;
  expectedTorchMajorMinor = lib.versions.majorMinor expectedTorchVersion;

  badRegistrationCheck = testers.testBuildFailure' {
    drv =
      (genKernelFlakeOutputs {
        inherit self;
        path = ../tests/kernels/silu-and-mul-bad-registration;
      }).packages.${stdenv.hostPlatform.system}.redistributable.torch-cuda;
    expectedBuilderExitCode = 1;
    expectedBuilderLogEntries = [
      "Found Torch library registrations that do not use `add_op_namespace_prefix`:"
    ];
  };

  # Test the CUDA/ROCm arch intersection functions used by the CMake
  # templates. `utils.cmake` is passed explicitly since the test script is
  # copied to the store without its sibling files.
  archIntersectionCheck =
    runCommand "arch-intersection-check"
      {
        nativeBuildInputs = [ cmake ];
      }
      ''
        cmake \
          -DUTILS_CMAKE=${../../kernel-builder/src/pyproject/templates/utils.cmake} \
          -P ${../../kernel-builder/tests/arch-intersection.cmake}
        touch $out
      '';

  # These are tests to verify that the validation function for entries
  # from `versions.nix` works correctly.
  torchVersionUtilsTestFailures =
    let
      inherit (import ./torch-version-utils.nix { inherit lib; })
        flattenSystems
        validateFlatTorchVersion
        validateTorchVersion
        validateUniqueTvmFfiVariants
        ;
      throws = expr: !(builtins.tryEval (builtins.deepSeq expr expr)).success;
      validVersion = {
        torchVersion = "2.13";
        cudaVersion = "13.0";
        systems = [
          "x86_64-linux"
          "aarch64-linux"
        ];
        bundleBuild = true;
      };
      flatVersion = {
        torchVersion = "2.13";
        cudaVersion = "13.0";
        system = "x86_64-linux";
        bundleBuild = true;
      };
    in
    lib.runTests {
      testValidateValid = {
        expr = validateTorchVersion validVersion;
        expected = validVersion;
      };
      testValidateMissingTorchVersion = {
        expr = throws (validateTorchVersion (builtins.removeAttrs validVersion [ "torchVersion" ]));
        expected = true;
      };
      testValidateMissingSystems = {
        expr = throws (validateTorchVersion (builtins.removeAttrs validVersion [ "systems" ]));
        expected = true;
      };
      testValidateUnknownAttr = {
        expr = throws (validateTorchVersion (validVersion // { cudaVerison = "13.0"; }));
        expected = true;
      };
      testValidateFlatValid = {
        expr = validateFlatTorchVersion flatVersion;
        expected = flatVersion;
      };
      testValidateFlatRejectsSystems = {
        expr = throws (validateFlatTorchVersion validVersion);
        expected = true;
      };
      testValidateFlatMissingSystem = {
        expr = throws (validateFlatTorchVersion (builtins.removeAttrs flatVersion [ "system" ]));
        expected = true;
      };
      testValidateRejectsSystem = {
        expr = throws (validateTorchVersion flatVersion);
        expected = true;
      };
      testFlattenSystems = {
        expr = flattenSystems [ validVersion ];
        expected = [
          {
            torchVersion = "2.13";
            cudaVersion = "13.0";
            system = "x86_64-linux";
            bundleBuild = true;
          }
          {
            torchVersion = "2.13";
            cudaVersion = "13.0";
            system = "aarch64-linux";
            bundleBuild = true;
          }
        ];
      };
      testFlattenSystemsValidates = {
        expr = throws (flattenSystems [ (validVersion // { cudaVerison = "13.0"; }) ]);
        expected = true;
      };
      testUniqueTvmFfiVariantsValid = {
        expr = validateUniqueTvmFfiVariants [
          (flatVersion // { tvmFfiVersion = "0.1"; })
          (flatVersion // { torchVersion = "2.12"; })
        ];
        expected = [
          (flatVersion // { tvmFfiVersion = "0.1"; })
          (flatVersion // { torchVersion = "2.12"; })
        ];
      };
      testUniqueTvmFfiVariantsRejectsDuplicate = {
        expr = throws (validateUniqueTvmFfiVariants [
          (flatVersion // { tvmFfiVersion = "0.1"; })
          (
            flatVersion
            // {
              torchVersion = "2.12";
              tvmFfiVersion = "0.1";
            }
          )
        ]);
        expected = true;
      };
      # While at it, let's also validate `versions.nix`.
      testDefaultVersionsValid = {
        expr = throws (validateUniqueTvmFfiVariants (flattenSystems (import ../versions.nix)));
        expected = false;
      };
    };

  fetchFromHuggingFaceCheck =
    runCommand "fetch-from-huggingface-check"
      {
        relu = fetchFromHuggingFace {
          repoId = "kernels-community/relu";
          type = "kernel";
          revision = "d649efb56fb249ac8f7a57fa1866728ad0c60e52";
          hash = "sha256-1CM0MGEOCqqnYV989jcUANEbiB727JftjXTdQVUHPwk=";
        };
      }
      ''
        test -d "$relu/build"
        # Download metadata must not leak into the output, it would make the
        # hash unstable.
        test ! -e "$relu/.cache"
        touch $out
      '';
in
assert lib.assertMsg (kernelBuildSets != [ ]) ''
  Torch minver/maxver filtering does not work: expected build sets with Torch ${expectedTorchVersion}, got no build sets.
'';
assert lib.assertMsg
  (builtins.all (buildSet: buildSet.torch.version == expectedTorchVersion) kernelBuildSets)
  ''
    Torch minver/maxver filtering does not work: expected only build sets with Torch ${expectedTorchVersion}, got: ${lib.concatStringsSep ", " kernelBuildSetTorchVersions}
  '';
assert lib.assertMsg
  (
    xpuMinverTorchVersions "xpu" != [ ]
    && builtins.all (v: lib.versionAtLeast v xpuTorchMinver) (xpuMinverTorchVersions "xpu")
  )
  ''
    general.xpu.torch-minver filtering does not work: expected XPU build sets with Torch >= ${xpuTorchMinver}, got: ${lib.concatStringsSep ", " (xpuMinverTorchVersions "xpu")}
  '';
assert lib.assertMsg
  (builtins.any (v: lib.versionOlder v xpuTorchMinver) (xpuMinverTorchVersions "cuda"))
  ''
    general.xpu.torch-minver must not affect other backends: expected CUDA build sets with Torch < ${xpuTorchMinver}, got: ${lib.concatStringsSep ", " (xpuMinverTorchVersions "cuda")}
  '';
assert lib.assertMsg ((filterBundle (_: true)).drvPath == fullBundleDrv) ''
  filterBundle does not work: a filter that accepts everything should give the full bundle.
'';
assert lib.assertMsg ((filterBundle (_: false)).drvPath != fullBundleDrv) ''
  filterBundle does not work: a filter that rejects everything should not give the full bundle.
'';
assert lib.assertMsg
  (
    (filterBundle (buildConfig: buildConfig.torchVersion == expectedTorchMajorMinor)).drvPath
    == fullBundleDrv
  )
  ''
    filterBundle does not work: filtering on Torch ${expectedTorchMajorMinor} should give the full bundle for relu-torch-bounds.
  '';
assert lib.assertMsg
  (
    (filterBundle (buildConfig: buildConfig.torchVersion != expectedTorchMajorMinor)).drvPath
    != fullBundleDrv
  )
  ''
    filterBundle does not work: filtering out Torch ${expectedTorchMajorMinor} should not give the full bundle for relu-torch-bounds.
  '';
assert lib.assertMsg
  (
    (incrementalFilterBundle (_: true)).drvPath
    == reluBoundsOutputs.packages.${stdenv.hostPlatform.system}.incremental.bundle.drvPath
  )
  ''
    incremental filterBundle does not work: a filter that accepts everything should give the full incremental bundle.
  '';
assert lib.assertMsg ((incrementalFilterBundle (_: true)).drvPath != fullBundleDrv) ''
  incremental filterBundle does not work: the incremental bundle should differ from the non-incremental bundle.
'';
assert lib.assertMsg (torchVersionUtilsTestFailures == [ ]) ''
  torch-version-utils tests failed: ${builtins.toJSON torchVersionUtilsTestFailures}
'';
runCommand "builder-nix-checks"
  {
    buildInputs = [
      archIntersectionCheck
      badRegistrationCheck
      fetchFromHuggingFaceCheck
    ];
  }
  ''
    touch $out
  ''
