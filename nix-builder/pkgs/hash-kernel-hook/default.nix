{ makeSetupHook, kernels-tool }:

makeSetupHook {
  name = "hash-kernel-hook";
  substitutions = {
    kernels_tool = kernels-tool;
  };
} ./hash-kernel-hook.sh
