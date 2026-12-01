{ makeSetupHook, kernels-tool }:

makeSetupHook {
  name = "zip-build-hook";
  substitutions = {
    kernels_tool = kernels-tool;
  };
} ./zip-build-hook.sh
