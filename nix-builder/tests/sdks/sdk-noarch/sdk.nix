# Variant of the noarch SDK without a backend (`sdk`).
{
  runCommand,

  variant,
}:

runCommand "sdk-noarch-${variant}" { inherit variant; } ''
  mkdir -p $out/$variant
  cp ${./python/__init__.py} $out/$variant/__init__.py
''
