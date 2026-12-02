# Kernels cache

`kernels` stores downloaded kernel builds in a local cache so subsequent loads
do not re-download files from the Hugging Face Hub. Only the build variant
compatible with your system is fetched during normal loading.

## Cache location

`kernels` resolves the cache directory in the following order of precedence:

1. `KERNELS_CACHE`: Overrides the cache directory for `kernels` only.
2. `HF_HUB_CACHE` (or legacy `HUGGINGFACE_HUB_CACHE`): Uses the Hugging Face Hub
   cache directory.
3. `$HF_HOME/hub`: Falls back to the `hub` subdirectory of `HF_HOME` (which
   defaults to `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface`).

See [Environment variables](env.md) for more details on configuring
`KERNELS_CACHE`.

## Cache layout

Kernel repositories use the Hugging Face Hub cache structure alongside a
directory for verification receipts:

```text
<cache_dir>/
├── .verified-kernels/
│   ├── digest/
│   └── signature/
└── kernels--<org>--<repo>/
    ├── blobs/
    ├── refs/
    │   ├── main
    │   └── v1
    └── snapshots/
        └── <commit>/
            └── build/
                └── <variant>/
```

- `kernels--<org>--<repo>/`: Stores cached files for a kernel repository.
- `blobs/`: Content-addressed files referenced by snapshots.
- `refs/`: Maps version branches (`v1`, `v2`) and revisions (`main`) to full
  40-character Git commit SHAs. `kernels` records resolved refs here when
  downloading so version and revision lookups work offline.
- `snapshots/<commit>/build/<variant>/`: Contains the downloaded files for a
  resolved commit and build variant.

## Verification receipts

When a kernel downloaded from the Hub passes verification, `kernels` writes a
receipt under `.verified-kernels/digest` or `.verified-kernels/signature` keyed
by repository ID, commit hash, and build variant. Future loads skip re-hashing
files or re-verifying the signature while still checking the signing certificate
against the active policy. Local kernels are never given receipts and are always
re-verified on load. See [Kernels security](security.md#verification-receipts)
for details.

## Inspecting the cache

Use [`kernels cache ls`](cli-cache.md) to list cached kernel versions and their
build variants without making network requests or importing kernel code:

```bash
kernels cache ls
```

You can inspect a custom directory with `--cache-dir PATH` or print JSON output
with `--json`. See [`kernels cache ls`](cli-cache.md) for all options and output
fields.

## Offline usage

To run in an offline environment, populate the cache while online and then
enable offline mode with `HF_HUB_OFFLINE=1`:

```bash
# 1. Pre-populate the cache while online
python -c 'from kernels import get_kernel; get_kernel("kernels-community/activation", version=1)'

# 2. Load from the local cache without network access
HF_HUB_OFFLINE=1 python your_script.py
```

For projects using a `kernels.lock` file, run `kernels download .` while online
to cache locked kernels for your platform (or pass `--all-variants` to cache
every build variant). You can then call [`~kernels.load_kernel`], which always
loads from the local cache without network requests, or call
[`~kernels.get_locked_kernel`] with `HF_HUB_OFFLINE=1`. See
[Lock kernel versions](locking.md) for details.

In offline mode, `version=` and branch or tag `revision=` lookups rely on
entries saved in `refs/` during an online download. If a ref is not cached, pass
the full Git commit SHA via `revision=<commit>` when that snapshot is already in
the cache. Publisher trust checks against the Hub API are skipped with a warning
in offline mode because the kernel was already cached.

## See also

- [Environment variables](env.md): Configure `KERNELS_CACHE` and offline flags.
- [kernels cache ls](cli-cache.md): Inspect cached kernel versions and variants.
- [Lock kernel versions](locking.md): Pre-download and load locked kernels.
- [Kernels security](security.md#verification-receipts): Learn how verification
  receipts work.
