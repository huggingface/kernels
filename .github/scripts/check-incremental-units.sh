#!/usr/bin/env bash
#
# Test that incremental builds only rebuild the compilation units that are
# affected by a change.
#
# Usage: check-incremental-units.sh <variant>
#
#   For example: check-incremental-units.sh torch212-cpu-x86_64-linux
#                check-incremental-units.sh tvm-ffi01-cpu-x86_64-linux
#                check-incremental-units.sh torch213-xpu20260-x86_64-linux
#
# This requires Nix >= 2.36 with the `ca-derivations`, `dynamic-derivations`,
# and `recursive-nix` experimental features (also for the daemon). The script
# works on a temporary copy of the kernel, the checkout is not modified.

set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <variant>" >&2
  exit 2
fi

variant=$1

# The system of the given variant.
system=$(printf '%s' "$variant" | sed -nE 's/^.*-([^-]+-(linux|darwin))$/\1/p')
if [ -z "$system" ]; then
  echo "Cannot determine the system of variant: $variant" >&2
  exit 2
fi


# Only build variants natively to avoid slow CPU emulation.
host=$(nix eval --impure --raw --expr builtins.currentSystem)
if [ "$system" != "$host" ]; then
  echo "Variant $variant is for $system, but this host is $host." >&2
  echo "Run this test on a native $system host." >&2
  exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

case "$variant" in
  tvm-ffi*)
    kernel=incremental-units-tvm-ffi
    binding=tvm-ffi-ext/tvm_ffi_binding.cpp
    # The tvm-ffi hipify requires the GPU sources to be in a directory with
    # `cuda` in its name.
    units=cuda
    header=common.h
    ;;
  *)
    kernel=incremental-units
    binding=torch-ext/torch_binding.cpp
    units=units
    header=units/common.h
    ;;
esac

case "$variant" in
  *-cpu-*)
    cpu=1
    scale_src=
    shift_src=
    changed_source=cpu/ops_cpu.cpp
    ;;
  *-xpu*)
    # The XPU units are SYCL sources in their own directory.
    cpu=0
    units=xpu
    header=xpu/common.h
    scale_src=xpu/scale.cpp
    shift_src=xpu/shift.cpp
    changed_source=$scale_src
    ;;
  *)
    cpu=0
    scale_src=$units/scale.cu
    shift_src=$units/shift.cu
    changed_source=$scale_src
    ;;
esac

# The number of compilation units that is rebuilt after chaning a non-binding
# source file: the modified unit and the binding.
changed_source_expected=2

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Work on a copy that is its own git repository, so that we can change the
# revision of the kernel without touching the checkout.
cp -r "$root/nix-builder/tests/kernels/$kernel" "$work/kernel"
cd "$work/kernel"
rm -f flake.lock
sed -i "s#kernel-builder.url = \"[^\"]*\"#kernel-builder.url = \"git+file://$root?shallow=1\"#" flake.nix
grep -q "kernel-builder.url = \"git+file://$root?shallow=1\"" flake.nix

git init -q .
commit() {
  git add -A
  git -c user.name=test -c user.email=test@invalid commit -q "$@"
}
commit -m "Initial commit"

failed=0

# Build the kernel and verify that the expected number of compilation units
# are recompiled. Args:
#
# (1) The name of the step.
# (2) The expected number of compilation units that are built.
build() {
  local step=$1 expected=$2
  local log="$work/$step.log"

  if ! nix build -L --no-link ".#incremental.redistributable.$variant" >"$log" 2>&1; then
    echo "[$variant] $step: build failed"
    grep -v "^warning" "$log" | tail -n 20
    exit 1
  fi

  # Ensure nix-ninja was used.
  if ! grep -q "nix-ninja-task: Linking" "$log"; then
    echo "[$variant] $step: nix-ninja was not used"
    failed=1
  fi

  local rebuilt count
  rebuilt=$(grep "nix-ninja-task: Building" "$log" | sed 's/.*\.dir\///; s/\.o$//' | sort | tr '\n' ' ')
  count=$(grep -c "nix-ninja-task: Building" "$log" || true)
  if [ "$count" = "$expected" ]; then
    echo "[$variant] $step: ok, rebuilt: ${rebuilt:-nothing}"
  else
    echo "[$variant] $step: expected $expected rebuilt units, got $count: ${rebuilt:-nothing}"
    failed=1
  fi
}

# Add a unique comment as a clean slate to avoid that we re-use builds from
# previous CI runs.
stamp="// run $(date +%s%N)"
for file in cpu/ops_cpu.cpp "$header" "$scale_src" "$shift_src" "$binding"; do
  if [ -n "$file" ]; then
    echo "$stamp" >>"$file"
  fi
done
commit -m "Unique stamp"

# The binding is always rebuilt, since it depends on the revision.
if [ $cpu = 1 ]; then
  build first 2
else
  build first 3
fi

# Changing the revision only rebuilds the binding.
commit --allow-empty -m "Change revision"
build revision 1

# Changing a source file rebuilds the unit that contains it.
echo "// changed" >>"$changed_source"
commit -a -m "Change $changed_source"
build source "$changed_source_expected"

# Changing the header rebuilds all units that include it.
if [ $cpu = 0 ]; then
  echo "// changed" >>"$header"
  commit -a -m "Change the header"
  build header 3
fi

if [ $failed != 0 ]; then
  echo "[$variant] incremental build checks failed"
  exit 1
fi
echo "[$variant] incremental build checks passed"
