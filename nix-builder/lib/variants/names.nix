{ lib }:

rec {
  # Use an underscore in variant names used as Nix attrs.
  attrName = lib.replaceStrings [ "." ] [ "_" ];

  mkNames = variant: archVariant: {
    inherit variant archVariant;
    attrName = attrName variant;
    archAttrName = attrName archVariant;
  };
}
