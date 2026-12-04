# The driver has already preprocessed the source for this architecture. Only
# cache the known single-input CUDA compilation stages, not host compilation.
real=$1
shift
args=("$@")
passthrough() { exec "$real" "${args[@]}"; }

[[ ${KERNEL_CUDA_CACHE_ACTIVE:-} == 1 ]] || passthrough

tool=${real##*/}
case "$tool" in
  ptxas) suffix=.ptx ;;
  cicc) suffix=.cpp1.ii ;;
  cudafe++) suffix=.cpp4.ii ;;
  *) passthrough ;;
esac

# The sccache adapters reconstruct commands on misses. Restrict each adapter
# to the argument and artifact layout emitted by the tested driver.
declare -A options=()
input=
genModuleId=0
while (( $# )); do
  case "$tool:$1" in
    cicc:--orig_src_path_name|cudafe++:--orig_src_path_name|\
    cicc:--orig_src_file_name|cudafe++:--orig_src_file_name|\
    cicc:--gen_c_file_name|cudafe++:--gen_c_file_name|\
    cicc:--stub_file_name|cudafe++:--stub_file_name|\
    cicc:--module_id_file_name|cudafe++:--module_id_file_name|\
    cicc:--gen_device_file_name|cicc:--include_file_name|cicc:-arch|cicc:-o|ptxas:-o)
      (( $# >= 2 )) || passthrough
      [[ -z ${options[$1]+set} && -n $2 && $2 != -* && $2 != *"$suffix" ]] || passthrough
      options[$1]=$2
      shift
      ;;
    cudafe++:--gen_module_id_file)
      (( genModuleId == 0 )) || passthrough
      genModuleId=1
      ;;
    ptxas:-arch=sm_[0-9]*|ptxas:-m64|ptxas:--compile-only|ptxas:-c|ptxas:-v|ptxas:--verbose|\
    cicc:--gnu_version=[0-9]*|cudafe++:--gnu_version=[0-9]*|\
    cicc:--c++17|cudafe++:--c++17|cicc:--c++20|cudafe++:--c++20|\
    cicc:--c++14|cudafe++:--c++14|cicc:--c++11|cudafe++:--c++11|\
    cicc:--display_error_number|cudafe++:--display_error_number|\
    cicc:--static-host-stub|cudafe++:--static-host-stub|\
    cicc:--device-hidden-visibility|cudafe++:--device-hidden-visibility|\
    cicc:--allow_managed|cudafe++:--allow_managed|\
    cicc:--extended-lambda|cudafe++:--extended-lambda|\
    cicc:--relaxed_constexpr|cudafe++:--relaxed_constexpr|\
    cicc:-m64|cudafe++:--m64|cudafe++:--parse_templates|\
    cicc:--no-version-ident|cicc:-ftz=[01]|cicc:-prec_div=[01]|cicc:-prec_sqrt=[01]|\
    cicc:-fmad=[01]|cicc:-fast-math|cicc:--gen_div_approx_ftz|cicc:-tused|\
    cicc:-extra-device-vectorization|cicc:--device-c|cudafe++:--device-c|\
    cicc:--diag_suppress=*|cudafe++:--diag_suppress=*|\
    cicc:--diag_warn=*|cudafe++:--diag_warn=*|cicc:--diag_error=*|cudafe++:--diag_error=*)
      ;;
    *:*"$suffix")
      [[ -z $input && $1 == /* && -f $1 ]] || passthrough
      # The cudafe adapter expects the input to be the final argument.
      [[ $tool != cudafe++ || $# == 1 ]] || passthrough
      input=$1
      ;;
    *) passthrough ;;
  esac
  shift
done

[[ -n $input ]] || passthrough
outputs=()
case "$tool" in
  ptxas)
    outputs=("${options[-o]:-}")
    ;;
  cicc)
    moduleId=${options[--module_id_file_name]:-}
    [[ -f $moduleId && $moduleId != *:* ]] || passthrough
    outputs=("${options[-o]:-}" "${options[--gen_c_file_name]:-}" \
      "${options[--stub_file_name]:-}" "${options[--gen_device_file_name]:-}")
    ;;
  cudafe++)
    (( genModuleId == 1 )) || passthrough
    outputs=("${options[--gen_c_file_name]:-}" "${options[--module_id_file_name]:-}")
    ;;
esac

# All produced artifacts belong to the launcher's private intermediate directory.
for out in "${outputs[@]}"; do
  [[ -n $out && ${out%/*} == "${input%/*}" ]] || passthrough
done

# The front ends receive the original source in addition to the preprocessed
# input. For cicc, the module ID is also an input produced by cudafe++.
if [[ $tool != ptxas ]]; then
  source=${options[--orig_src_path_name]:-}
  [[ -f $source && $source != *:* ]] || passthrough
  export SCCACHE_EXTRAFILES="$source"
  if [[ $tool == cicc ]]; then
    export SCCACHE_EXTRAFILES="$source:$moduleId"
  fi
fi

# Hash the complete command, including output paths that sccache normally
# ignores, and the paths used by the CUDA tools to resolve their own inputs.
export SCCACHE_C_CUSTOM_CACHE_BUSTER=$(printf '%s\0' \
  "$SCCACHE_C_CUSTOM_CACHE_BUSTER" "$PWD" "${NVVMIR_LIBRARY_DIR:-}" \
  "${LD_LIBRARY_PATH:-}" "${SOURCE_DATE_EPOCH:-}" "${args[@]}" | sha256sum | cut -d' ' -f1)

sccache "$real" "${args[@]}" || passthrough
for out in "${outputs[@]}"; do
  [[ -f $out ]] || passthrough
done
