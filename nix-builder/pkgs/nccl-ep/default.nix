{ callPackage }:

let
  mkNcclEp = callPackage ./generic.nix { };
in
{
  inherit mkNcclEp;

  nccl-ep_0_2_0 =
    nccl:
    mkNcclEp {
      inherit nccl;
      version = "0.2.0";
      wheels = {
        x86_64-linux.cuda13 = {
          url = "https://files.pythonhosted.org/packages/b5/80/2e510944b5993adb368a37241742e257b2c45b152b3e93f83011be74285e/nccl_extensions-0.2.0-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl";
          sha256 = "7db0d5980c734fa94823125d35e1024af86090c7b8f5ffe7de3ba2d242dc52e9";
        };
        aarch64-linux.cuda13 = {
          url = "https://files.pythonhosted.org/packages/a9/6f/5144b170010058910672e9a5f8e02898c8831d8b2be0740ef30ef89d51c7/nccl_extensions-0.2.0-cp312-cp312-manylinux_2_24_aarch64.manylinux_2_28_aarch64.whl";
          sha256 = "6ec10419199cf662519deaa5a7ebf9b8f8c6bcab26623b31a78af4b44ab20a4f";
        };
      };
    };
}
