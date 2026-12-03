{
  callPackage,
}:

let
  generic = callPackage ./generic.nix { };
in
{
  triton-xpu_3_6_0 = generic {
    version = "3.6.0";
    url = "https://download.pytorch.org/whl/triton_xpu-3.6.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-WM1zFm+4jIkNP35TyaslJUFhT6ygcJ6Ju15cYeNjwgw=";
  };

  triton-xpu_3_7_0 = generic {
    version = "3.7.0";
    url = "https://download.pytorch.org/whl/triton_xpu-3.7.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-HiBLsYRJjwIo3eC8dkeIrvSjE15SCejSWQJ1hmbDCqg=";
  };

  triton-xpu_3_7_1 = generic {
    version = "3.7.1";
    url = "https://download-r2.pytorch.org/whl/triton_xpu-3.7.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-69d2XCnsKJ3OQSWumuABCUUyTRbDLOCGbBfGmyc7V/8=";
  };

  triton-xpu_3_7_2 = generic {
    version = "3.7.2";
    url = "https://download.pytorch.org/whl/triton_xpu-3.7.2-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-Vgtk8KGUCN7jmx49CN9hT8m7KUqTCkP/E2HRvhLwyYA=";
  };

  triton-xpu_3_8_0 = generic {
    version = "3.8.0";
    url = "https://download.pytorch.org/whl/triton_xpu-3.8.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-r8W70Ter/+iBD4uLfcZU/zdJe7KLspPT/qag5PH7qwk=";
  };

  triton-xpu_3_9_0 = generic {
    version = "3.9.0";
    url = "https://download.pytorch.org/whl/triton_xpu-3.9.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-CoL7VLDomd45COY1Ib1L65+CN6eOVBc54KqVXX5LmqY=";
  };

  triton-xpu_3_9_1 = generic {
    version = "3.9.1";
    url = "https://huggingface.co/buckets/kernels-community/pytorch-rc/resolve/2.16.0/rc2/triton_xpu-3.9.1-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
    hash = "sha256-MAHWmgw3wUxlxiIc26YPBGF38WVcUzQOCRRR1EO2iao=";
  };
}
