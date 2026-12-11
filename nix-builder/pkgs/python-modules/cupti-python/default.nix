{
  callPackage,
  cudaPackages,
}:

let
  generic = callPackage ./generic.nix { };

  versions = {
    "13.4" = {
      version = "13.4.0";
      hashes = {
        x86_64-linux = "sha256-OMr/i6qbr868gtGwSmr1jSwBlCCPhvavE/SkmPWP8mk=";
        aarch64-linux = "sha256-aDCxEjJTby+9salK8uX+hltDbRKVLhgFDeFGpki0jZI=";
      };
    };
    "13.5" = {
      version = "13.5.0";
      hashes = {
        x86_64-linux = "sha256-DGMpsgHxKBQaMgkuQf6VNJkYVHLLmsVlyqjQJNLF5/8=";
        aarch64-linux = "sha256-Xmibh1CpFTqCGPSa2S5kp518B++Qm/YRBoefXCEfHOg=";
      };
    };
  };
in
generic (
  versions.${cudaPackages.cudaMajorMinorVersion}
    or (throw "cupti-python is not available for CUDA ${cudaPackages.cudaMajorMinorVersion}")
)
