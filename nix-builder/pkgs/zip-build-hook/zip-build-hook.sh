#!/bin/sh

echo "Sourcing zip-build-hook.sh"

zipBuildHook() {
  # `buildLayout` is `files` (the default) or `zip`.
  if [ "${buildLayout-files}" = "zip" ]; then
    echo "Zipping builds with the ZIP build layout"
    @kernel_builder@/bin/kernel-builder zip-build $out/
  fi
}

if [ -z "${dontZipBuild-}" ]; then
  postFixupHooks+=(zipBuildHook)
fi
