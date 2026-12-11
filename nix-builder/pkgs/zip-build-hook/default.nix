{ makeSetupHook, kernel-tool }:

makeSetupHook {
  name = "zip-build-hook";
  substitutions = {
    kernel_tool = kernel-tool;
  };
} ./zip-build-hook.sh
