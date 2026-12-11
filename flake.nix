{
  description = "Kernels";

  nixConfig = {
    extra-substituters = [ "https://huggingface.cachix.org" ];
    extra-trusted-public-keys = [
      "huggingface.cachix.org-1:ynTPbLS0W8ofXd9fDjk1KvoFky9K2jhxe6r4nXAkc/o="
    ];
  };

  inputs = {
    flake-utils.url = "github:numtide/flake-utils";
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable-small";
    flake-compat.url = "github:edolstra/flake-compat";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      flake-compat,
      flake-utils,
      nixpkgs,
      rust-overlay,
    }:
    let
      # Git provenance (`{ commit, dirty }` or `null`) of the `kernels`
      # flake itself.
      builderProvenance = import ./nix-builder/lib/flake-outputs/flake-provenance.nix {
        inherit (nixpkgs) lib;
      } self;

      inherit
        (import ./nix-builder/lib/build-sets.nix {
          inherit nixpkgs rust-overlay;
        })
        mkBuildSets
        partitionBuildSetsBySystem
        partitionBuildSetsBySystemBackend
        ;
      inherit (import ./nix-builder/lib/cache.nix) mkForCache;

      systems = with flake-utils.lib.system; [
        aarch64-darwin
        aarch64-linux
        x86_64-linux
      ];

      inherit (import ./nix-builder/lib/torch-version-utils.nix { inherit (nixpkgs) lib; })
        flattenSystems
        ;

      torchVersions' = flattenSystems (import ./nix-builder/versions.nix);

      defaultBuildSets = mkBuildSets [ ] torchVersions' systems;
      defaultBuildSetsPerSystem = partitionBuildSetsBySystem defaultBuildSets;

      mkBuildPerSystem =
        systems:
        builtins.listToAttrs (
          builtins.map (system: {
            name = system;
            value = nixpkgs.legacyPackages.${system}.callPackage ./nix-builder/lib/build.nix { };
          }) systems
        );
      buildPerSystem = mkBuildPerSystem systems;

      # Build sets for the given overlays and Torch versions (a function from
      # the default version set to the versions to build for), by system.
      mkBuildSetsPerSystem =
        overlays: torchVersions:
        assert
          (builtins.isFunction torchVersions)
          || abort "`torchVersions` must be a function taking one argument (the default version set, flattened to one entry per system)";
        partitionBuildSetsBySystem (mkBuildSets overlays (torchVersions torchVersions') systems);

      # The lib output consists of two parts:
      #
      # - Per-system build functions.
      # - `genKernelFlakeOutputs`, which can be used by downstream flakes to make
      #   standardized outputs (for all supported systems).
      lib = rec {
        allBuildVariantsJSON =
          let
            buildVariants =
              (import ./nix-builder/lib/build-variants.nix {
                inherit (nixpkgs) lib;
              }).buildVariants
                torchVersions';
          in
          builtins.toJSON buildVariants;
        genKernelFlakeOutputs =
          {
            path,
            rev ? null,
            self ? null,

            # This option is not documented on purpose. You should not use it,
            # if a kernel cannot be imported, it is non-compliant. This is for
            # one exceptional case: packaging a third-party kernel (where you
            # want to stay close to upstream) where importing the kernel will
            # fail in a GPU-less sandbox. Even in that case, it's better to lazily
            # load the part with this functionality.
            doGetKernelCheck ? true,

            pythonCheckInputs ? pkgs: [ ],
            pythonNativeCheckInputs ? pkgs: [ ],
            torchVersions ? _: torchVersions',

            # Additional nixpkgs overlays for the package sets that the kernel
            # is built with. They are applied after the standard builder overlays.
            overlays ? [ ],

            # Build a kernel incrementally with nix-ninja. Requires Nix >= 2.36
            # with the `ca-derivations`, `dynamic-derivations`, and `recursive-nix`
            # experimental features.
            useNixNinja ? false,
          }:
          let
            buildSetsPerSystem = mkBuildSetsPerSystem overlays torchVersions;
            outputsFor =
              useNixNinja:
              flake-utils.lib.eachSystem systems (
                system:
                nixpkgs.legacyPackages.${system}.callPackage
                  ./nix-builder/lib/flake-outputs/gen-kernel-flake-outputs.nix
                  {
                    inherit
                      path
                      rev
                      self
                      builderProvenance
                      doGetKernelCheck
                      pythonCheckInputs
                      pythonNativeCheckInputs
                      ;
                    build = buildPerSystem.${system}.override { inherit useNixNinja; };
                    buildSets = buildSetsPerSystem.${system} or [ ];
                  }
              );
            regular = outputsFor useNixNinja;
            incremental = outputsFor true;
          in
          regular
          // {
            packages = nixpkgs.lib.mapAttrs (
              system: packages: packages // { incremental = incremental.packages.${system}; }
            ) regular.packages;
            devShells = nixpkgs.lib.mapAttrs (
              system: devShells: devShells // { incremental = incremental.devShells.${system}; }
            ) regular.devShells;
            lib = nixpkgs.lib.mapAttrs (
              system: lib: lib // { incremental = incremental.lib.${system}; }
            ) regular.lib;
          };

        # Generate flake outputs for an SDK (for all supported systems).
        genSdkFlakeOutputs =
          {
            torchVersions ? _: torchVersions',
            overlays ? [ ],
            ...
          }@args:
          let
            buildSetsPerSystem = mkBuildSetsPerSystem overlays torchVersions;
          in
          flake-utils.lib.eachSystem systems (
            system:
            nixpkgs.legacyPackages.${system}.callPackage
              ./nix-builder/lib/flake-outputs/gen-sdk-flake-outputs.nix
              (
                builtins.removeAttrs args [
                  "torchVersions"
                  "overlays"
                ]
                // {
                  inherit builderProvenance;
                  buildSets = buildSetsPerSystem.${system} or [ ];
                }
              )
          );
      };
    in
    flake-utils.lib.eachSystem systems (
      system:
      let
        # Plain nixkpgs that we use to access utility functions.
        pkgs = nixpkgs.legacyPackages.${system};
        inherit (nixpkgs) lib;

        buildSets = defaultBuildSetsPerSystem.${system};
        buildSetsByBackend = (partitionBuildSetsBySystemBackend defaultBuildSets).${system};
        defaultBackend = if system == "aarch64-darwin" then "metal" else "cuda";
        buildSet = builtins.head buildSetsByBackend.${defaultBackend};

        # Dev shells per framework.
        devShellByBackend = lib.mapAttrs (
          backend: buildSet:
          with (builtins.head buildSet).pkgs;
          let
            inherit (builtins.head buildSet) torch python3;
            rust = rust-bin.stable.latest.default.override {
              extensions = [
                "rust-analyzer"
                "rust-src"
              ];
            };
          in
          mkShell {
            nativeBuildInputs = [
              kernel-builder
              kernel-tool
              nodejs # For hf-doc-builder.
              pinact
              pkg-config
              prettier
              rust
              uv # For `make bump-dev` / `make pre-release` to refresh kernels/uv.lock.
            ];
            buildInputs = [
              black
              isort
              mypy
              pre-commit
              pyright
              ruff
            ]
            ++ (with python3.pkgs; [
              ast-serialize
              docutils
              huggingface-hub
              jax
              jax-tvm-ffi
              maturin
              mktestdocs
              openssl.dev
              pytest
              pytest-benchmark
              pytest-cov
              pyyaml
              sigstore
              tabulate
              tomlkit
              torch
              tvm-ffi
              types-pyyaml
              types-requests
              types-tabulate
              venvShellHook
            ])
            # For testing CUDA version detection in kernels.
            ++ lib.optional (lib.meta.availableOn stdenv.hostPlatform cudaPackages.cuda_cudart) cudaPackages.cuda_cudart;

            RUST_SRC_PATH = "${rust}/lib/rustlib/src/rust/library";

            venvDir = "./.venv";

            postVenvCreation = ''
              unset SOURCE_DATE_EPOCH
              ( cd kernels && maturin develop )
              pre-commit install
            '';

            postShellHook = ''
              maturin develop --manifest-path kernels/Cargo.toml --skip-install
            '';

          }
        ) buildSetsByBackend;
      in
      rec {
        checks.default = pkgs.callPackage ./nix-builder/lib/checks.nix {
          inherit buildSets self;
          inherit (buildSet.pkgs) fetchFromHuggingFace;
          inherit (self.lib) genKernelFlakeOutputs;
          build = buildPerSystem.${system};
        };

        devShells = devShellByBackend // {
          default = devShellByBackend.${if system == "aarch64-darwin" then "metal" else "cuda"};
        };

        formatter = pkgs.nixfmt-tree;

        packages = rec {
          inherit (buildSet.pkgs) kernel-builder kernel-tool kernel-port;
          kernels = buildSet.overrideTorch buildSet.pkgs.python3.pkgs.kernels;

          update-build = pkgs.writeShellScriptBin "update-build" ''
            ${kernel-builder}/bin/kernel-builder update-build ''${1:-build.toml}
          '';

          forCache = mkForCache pkgs (
            builtins.filter (buildSet: buildSet.buildConfig.bundleBuild or false) buildSets
          );

          forCacheNonBundle = mkForCache pkgs (
            builtins.filter (buildSet: !(buildSet.buildConfig.bundleBuild or false)) buildSets
          );

          # This package set is exposed so that we can prebuild the Torch versions.
          torch = builtins.listToAttrs (
            map (buildSet: {
              name = buildSet.variants.torch.arch;
              value = buildSet.torch;
            }) buildSets
          );
        };
      }
    )
    // {
      inherit lib;
    };
}
