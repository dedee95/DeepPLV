# third_party/

`third_party/prodigal/` holds the upstream Prodigal v2.6.3 sources
(Doug Hyatt, https://github.com/hyattpd/Prodigal, GPL-3.0). They are **not
committed**: the build extracts the 50 metagenomic training models from
upstream `training.c` / `metagenomic.c` at compile time.

Populate it with

    scripts/fetch_upstream.sh            # download the v2.6.3 release tarball (sha256-pinned)
    scripts/fetch_upstream.sh --build    # ... and compile upstream (reference binary for the parity tests)
    PRODIGAL_SRC=/path/to/Prodigal scripts/fetch_upstream.sh   # copy a local checkout instead

or point the build elsewhere with `PRODIGAL_UPSTREAM_DIR=/path/to/Prodigal`.
