# Third-Party Notices and Upstream Attribution

DeepPLV embeds native Rust bioinformatics libraries adapted from
[`jsaldk/fastbio`](https://github.com/jsaldk/fastbio) to provide a zero-dependency,
high-speed standalone binary on macOS and Linux. Scientific credit for each
embedded bioinformatics algorithm belongs to the original authors below:

1. **Prodigal v2.6.3 (`crates/vendor/prodigal-fast`)**
   - Original authors: Doug Hyatt, Gwo-Liang Chen, Philip F. LoCascio, Miriam L. Land,
     Frank W. Larimer, and Loren J. Hauser (ORNL / University of Tennessee).
   - Paper: Hyatt D. *et al.* "Prodigal: prokaryotic gene recognition and translation
     initiation site identification." *BMC Bioinformatics* 11, 119 (2010).
     https://doi.org/10.1186/1471-2105-11-119
   - Rust port: `prodigal-fast` from `jsaldk/fastbio`.
   - License: GPL-3.0-or-later (`crates/vendor/prodigal-fast/LICENSE`).

2. **HMMER 3.4 & Easel (`crates/vendor/hmmer-fast`)**
   - Original authors: Sean R. Eddy and the HMMER development team (Eddy/Rivas Lab,
     Harvard University / HHMI Janelia).
   - Paper: Eddy SR (2011). "Accelerated Profile HMM Searches." *PLoS Comput Biol*
     7(10): e1002195. https://doi.org/10.1371/journal.pcbi.1002195
   - Rust port: `hmmer-fast` from `jsaldk/fastbio`.
   - License: BSD-3-Clause (`crates/vendor/hmmer-fast/LICENSE`).

3. **NCBI BLAST+ `blastn` (`crates/vendor/blastn-fast`)**
   - Original authors: Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers,
     David J. Lipman, Christiam Camacho, Thomas L. Madden, and the NCBI BLAST+ team.
   - Paper: Camacho C. *et al.* "BLAST+: architecture and applications."
     *BMC Bioinformatics* 10, 421 (2009). https://doi.org/10.1186/1471-2105-10-421
   - Rust port: `blastn-fast` from `jsaldk/fastbio`.
   - License: MIT (`crates/vendor/blastn-fast/LICENSE`).

4. **NCBI BLAST+ `blastp` (`crates/vendor/blastp-fast`)**
   - Original authors: Stephen F. Altschul, Christiam Camacho, Alejandro A. Schaffer,
     Yi-Kuo Yu, Thomas L. Madden, and the NCBI BLAST+ team.
   - Paper: Altschul SF *et al.* *Nucleic Acids Res* 25:3389-3402 (1997);
     Camacho C. *et al.* *BMC Bioinformatics* 10, 421 (2009).
   - Rust port: `blastp-fast` from `jsaldk/fastbio`.
   - License: CC0-1.0 / Public Domain (`crates/vendor/blastp-fast/LICENSE`).
