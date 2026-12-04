{
  lib,
  coreutils,
  makeSetupHook,
  runCommand,
  runtimeShell,
  sccache,
  writeShellScript,
}:
nvcc:
let
  stageWrapper = writeShellScript "cached-cuda-stage" ''
    export PATH=${
      lib.makeBinPath [
        sccache
        coreutils
      ]
    }:$PATH
    ${builtins.readFile ./cuda-cache-stage.sh}
  '';
  stageTools = runCommand "cuda-stage-wrappers" { } ''
    mkdir -p $out/bin
    ciccDir=$(sed -n 's/^[[:space:]]*CICC_PATH[[:space:]]*=[[:space:]]*//p' ${nvcc}/bin/nvcc.profile | tail -1)
    test -x "$ciccDir/cicc"
    for tool in ptxas cudafe++ cicc; do
      real=${nvcc}/bin/$tool
      if [[ "$tool" == cicc ]]; then real="$ciccDir/cicc"; fi
      cat > "$out/bin/$tool" <<EOF
    #!${runtimeShell}
    exec ${stageWrapper} "$real" "\$@"
    EOF
      chmod +x "$out/bin/$tool"
    done
  '';

  # Keep NVCC itself in charge of its compilation graph and device linking.
  # Only replace the executables called for the three cacheable stages.
  cachedNvcc = nvcc.overrideAttrs (old: {
    postFixup = (old.postFixup or "") + ''
      rm "$out/bin/ptxas" "$out/bin/cudafe++"
      ln -s ${stageTools}/bin/ptxas "$out/bin/ptxas"
      ln -s ${stageTools}/bin/cudafe++ "$out/bin/cudafe++"
      printf '\nCICC_PATH = %s/bin\n' ${stageTools} >> "$out/bin/nvcc.profile"
    '';
  });

  launcher = writeShellScript "cuda-cache-launcher" ''
    compiler=$1
    shift
    [[ ''${KERNEL_CUDA_CACHE_READY:-} == 1 ]] || exec "$compiler" "$@"
    # Driver environment flags can contain their own intermediate-file options.
    [[ -z ''${NVCC_PREPEND_FLAGS:-} && -z ''${NVCC_APPEND_FLAGS:-} ]] || exec "$compiler" "$@"
    source=""
    compile=0
    for arg in "$@"; do
      case "$arg" in
        -c|--compile|-dc|--device-c) compile=1 ;;
        *.cu)
          [[ -z $source ]] || exec "$compiler" "$@"
          source="$arg"
          ;;
        --keep|-keep|--save-temps|-save-temps|--keep-dir|-keep-dir|--keep-dir=*|-keep-dir=*|--options-file|-optf|--options-file=*|-optf=*|@*) exec "$compiler" "$@" ;;
      esac
    done
    [[ $compile == 1 && -n $source ]] || exec "$compiler" "$@"
    id=$(printf '%s\0' "$source" | ${coreutils}/bin/sha256sum | cut -d' ' -f1)
    dir="$PWD/.nvcc-cache/$id"
    mkdir -p "$PWD/.nvcc-cache"
    # A concurrent compile of the same source must not share intermediates.
    mkdir "$dir" || exec "$compiler" "$@"
    trap 'rm -rf "$dir"' EXIT
    export KERNEL_CUDA_CACHE_ACTIVE=1
    if ! "$compiler" "$@" --keep --keep-dir "$dir"; then
      # A failed cached invocation must not prevent a conventional build.
      echo "Cached CUDA compilation failed, retrying without cache" >&2
      unset KERNEL_CUDA_CACHE_ACTIVE
      rm -rf "$dir"
      trap - EXIT
      exec "$compiler" "$@"
    fi
  '';
in
{
  compiler = cachedNvcc;
  salt = "${nvcc}-${sccache}-${stageWrapper}";
  hook = makeSetupHook {
    name = "cuda-compiler-cache-hook";
    propagatedBuildInputs = [ sccache ];
    substitutions = {
      inherit sccache;
      cuda_compiler = cachedNvcc;
      cuda_launcher = launcher;
    };
  } ./cuda-compiler-cache-hook.sh;
}
