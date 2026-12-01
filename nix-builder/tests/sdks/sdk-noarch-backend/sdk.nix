# Variant of the noarch SDK for a specific backend (`sdk-<backend>`).
{
  runCommand,

  variant,
}:

runCommand "sdk-noarch-backend-${variant}" { inherit variant; } ''
  mkdir -p $out/$variant
  cp ${./python/__init__.py} $out/$variant/__init__.py
''
