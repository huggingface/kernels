use std::path::PathBuf;

use clap::{Parser, Subcommand};
use eyre::Result;

mod card;

mod check_abi;
use check_abi::{run_check_abi, CheckAbiArgs};

mod hash;
use hash::hash_kernel;

mod provenance;
use provenance::{add_provenance, GitState};

mod validate_builds;
use validate_builds::check_builds;

mod zip_build;
use zip_build::zip_build;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Add provenance to the metadata of built kernels or SDKs.
    AddProvenance {
        /// JSON file with the provenance of the kernel (or SDK) and of the
        /// `kernel-builder` sources (their git state). Unknown provenance must
        /// be `null`, e.g.:
        /// `{"kernel": {"commit": "<SHA>", "dirty": false}, "builder": null}`.
        #[arg(name = "PROVENANCE")]
        provenance: PathBuf,

        /// Directory with the build variants.
        #[arg(name = "KERNEL_DIR")]
        kernel_dir: Option<PathBuf>,
    },

    /// Check the ABI compatibility of a kernel extension.
    CheckAbi(CheckAbiArgs),

    /// Validate kernel builds.
    CheckBuilds {
        #[arg(name = "KERNEL_DIR")]
        kernel_dir: Option<PathBuf>,
    },

    /// Render the CARD.md template for a kernel.
    FillCard {
        /// Kernel source directory (current directory when not specified).
        #[arg(value_name = "KERNEL_DIR")]
        kernel_dir: Option<PathBuf>,

        /// File to write the rendered card to (defaults to stdout).
        #[arg(value_name = "OUTPUT")]
        output: Option<PathBuf>,
    },

    /// Hash the builds of a kernel.
    Hash {
        #[arg(name = "KERNEL_DIR")]
        kernel_dir: Option<PathBuf>,
    },

    /// Zip the build variants of a kernel or SDK.
    ZipBuild {
        /// Directory with the build variants.
        #[arg(name = "VARIANTS_DIR")]
        variants_dir: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::AddProvenance {
            provenance,
            kernel_dir,
        } => add_provenance(kernel_dir, GitState::from_file(provenance)?),
        Commands::CheckAbi(args) => run_check_abi(args),
        Commands::CheckBuilds { kernel_dir } => {
            check_builds(kernel_dir)?;
            Ok(())
        }
        Commands::FillCard { kernel_dir, output } => card::fill_card(kernel_dir, output),
        Commands::Hash { kernel_dir } => hash_kernel(kernel_dir),
        Commands::ZipBuild { variants_dir } => zip_build(variants_dir),
    }
}
