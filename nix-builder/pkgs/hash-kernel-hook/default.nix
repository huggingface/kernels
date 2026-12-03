{ makeSetupHook, kernel-tool }:

makeSetupHook {
  name = "hash-kernel-hook";
  substitutions = {
    kernel_tool = kernel-tool;
  };
} ./hash-kernel-hook.sh
