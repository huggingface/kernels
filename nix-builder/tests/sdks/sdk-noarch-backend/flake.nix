{
  description = "Noarch SDK with a variant per backend (test)";

  inputs = {
    kernel-builder.url = "path:../../../..";
  };

  outputs =
    { self, kernel-builder }:
    kernel-builder.lib.genSdkFlakeOutputs {
      inherit self;

      name = "sdk-noarch-backend";
      repoId = "kernels-test/sdk-noarch-backend";
      version = 1;
      license = "Apache-2.0";

      python = null;

      mkVariant =
        { buildSet, variant, ... }:
        buildSet.pkgs.callPackage ./sdk.nix { inherit variant; };

      mkTests = _: ./tests;
    };
}
