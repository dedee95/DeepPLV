# Robust Polinton-like Virus (PLV) Identification with DeepPLV
![DeepPLV version](https://img.shields.io/badge/Version-1.1.0-0a7f5a)
![Rust Version](https://img.shields.io/badge/Rust-%3E%3D1.88-327ec2?logo=rust&logoColor=white)
![GPL v3 license](https://img.shields.io/badge/License-GPLv3-yellow.svg)
![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macOS-orange.svg)

<img src="https://raw.githubusercontent.com/dedee95/DeepPLV/main/images/DeepPLV.logo.png" alt="DeepPLV logo" width="400">

DeepPLV is a tool to identify Polinton-like virus (PLV) insertion in eukaryotic genome assemblies. DeepPLV integrates Deep Neural Networks and hallmark profile hidden Markov model (HMM) search for robust PLV identification.

**Getting started with DeepPLV**

```bash
DeepPLV end-to-end <genome.fa.gz>
```

## Table of Contents
1. [Installation](#installation)
   - [Manual Installation](#1manual-installation)
   - [Conda Installation](#2conda-installation)
2. [Quick Usage Guide](#quick-usage-guide)
3. [Downloading Additional Database](#downloading-additional-database)
4. [DeepPLV end-to-end](#deepplv-end-to-end)
5. [DeepPLV plot](#deepplv-plot)
6. [PLV Hallmark Genes List](#plv-hallmark-genes-list)
7. [Citing DeepPLV](#citing-deepplv)

---

> ### Migration Notes!
> *DeepPLV was initially written in [Python](https://github.com/dedee95/DeepPLV/releases/tag/v1.0.0) and relied on several external dependencies, including torch, NumPy, pyfastx, pyrodigal, pyhmmer, matplotlib, scikit-learn, joblib, and BLAST+. Those dependencies consume a substantial amount of memory and take substantial time during installation, especially PyTorch. Therefore, we rewrote all DeepPLV functionality in native Rust for runtime speed and memory efficient. We thank [fastbio](https://github.com/jsaldk/fastbio) for rewriting several bioinformatics tools in Rust, including Prodigal v2.6.3, HMMER 3.4, NCBI BLAST+, etc. However, all credit for those incredible tools still belongs to the original [authors](THIRD_PARTY_NOTICES.md).* 


## Installation
DeepPLV has been tested and works well on Linux (Ubuntu and CentOS) and macOS (Apple Silicon). 

### 1.Manual Installation
To install DeepPLV, clone this repository, then run the installer script.
```bash
git clone https://github.com/dedee95/DeepPLV.git
cd DeepPLV
./install.sh
```

User can also enable GPU acceleration in Apple Metal or NVIDIA (Optional):
```bash
./install.sh --gpu
```

Additional optional installer flags:
- `--cn`: Use mainland China mirrors (`rsproxy.cn`) for `rustup` and `crates.io` during manual installation (`./install.sh --cn`).
- `--portable`: Skip host-specific CPU optimizations (`-C target-cpu=native`) on heterogeneous HPC clusters where login and compute node CPUs differ.
- `--clean`: Remove Cargo's `target/` build cache after installation to save disk space.

### 2.Conda Installation
Currently we're register DeepPLV to Bioconda repository. In the future, DeepPLV can be installed directly via Conda:
```
conda install -c bioconda deepplv
```

## Quick Usage Guide
Currently, DeepPLV contains 5 independent modules. To check whether DeepPLV is successfully installed, the user can type `DeepPLV -h`. If it shows the help message, DeepPLV is ready to use.

```
DeepPLV: A hybrid deep learning and hallmark guided PLV identification in eukaryotic genomes

Usage: DeepPLV <modules> [options]

Modules:
end-to-end   End-to-end robust PLV identification.
scan         Identify PLV in eukaryotic genome assembly.
plot         Generate ORF architecture and synteny plot.
classify     Classify retained PLVs by their lineage.
download     Download and extract additional database.

Use DeepPLV <module> -h for detailed help message of each module.
```

### Downloading Additional Database
The primary database for DeepPLV includes the hallmark HMM profiles and DeepPLV Safetensors model weights. Once this database is available in the same directory, you are ready. Other databases are optional. However, DeepPLV will automatically recognize this database directory when the installation is successful.

```
database/
 ├── PLV_hallmarks.hmm
 ├── MCP_nonPLV.hmm
 ├── deepplv.safetensors
 └── svm_embedding_mean_max.safetensors
```

Additional databases (Pfam and NCBI PGAP) should be downloaded for PLV’s ORF annotation. This step is optional; the user can skip it if there is not enough space available. To download the database, the user can type:

```
DeepPLV download
```

This step might take 5-10 minutes, depending on the user's internet bandwidth. Alternatively, the user can download and extract the additional database manually, then move it to the same directory as the PLV hallmark HMM and DeepPLV model weights.
```
wget https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz
wget https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.HMM.tgz
wget https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.tsv
```

### DeepPLV end-to-end 
Inspired by [geNomad](https://github.com/apcamargo/genomad/), this module performs end-to-end PLV identification in eukaryotic genome assembly. To see all parameters in this module, the user can type `DeepPLV end-to-end -h`.
```
Usage: DeepPLV end-to-end <genome.fa> [OPTIONS]

Mandatory:
  genome                   Specify eukaryotic genome in FASTA file (.gz is accepted)

Optionals:
  -db, --db DIR            Database directory containing HMM profiles and weights  [default: auto-detect]
  -p, --prefix PREFIX      Output and PLV identifier prefix                        [default: DeepPLV]
  -o, --outdir DIR         Result directory                                        [default: ./DeepPLV_YYYYMMDD]
  -g, --gff FILE           Host GFF/GFF3/GTF annotation                            [default: none]
  -t, --threads INT        Identification CPU/HMMER threads                        [default: 4]
  --device MODE            Inference device: auto, cpu, cuda:N, metal:N            [default: auto]
  -h, --help               Show this help message and exit
```

We prepared a small genome to test whether DeepPLV works properly. This genome is from a protist (*Rhinomonas nottbecki*) sequenced by [Bulzu et al. 2025](https://link.springer.com/article/10.1186/s40168-025-02148-0). 

```
DeepPLV end-to-end test/Rhinomonas_nottbecki.fa.gz -p rhinot -t 10
```

By default, this module will generate the following file if there is a PLV insertion.

```
DeepPLV_20261206/
 ├── classification/        | PLV lineages classification details
 ├── marker/                | Extracted protein sequence from hallmark genes
 ├── rhinot.func.tsv        | Functional annotation file
 ├── rhinot.orf.pdf         | PLV ORF architecture visualization
 ├── rhinot.plv.cds         | CDS sequence of each retained PLV
 ├── rhinot.plv.fna         | Nucleotide sequence of each retained PLV
 ├── rhinot.plv.gff3        | Annotation file of each retained PLV
 ├── rhinot.plv.pep         | Protein sequence of each retained PLV
 ├── rhinot.summary.tsv     | Summary information of each retained PLV
 └── run.log                | Detailed running log information
```

The most important file to take a look at first is `<prefix>.summary.tsv`. Users must read this file first to see how many PLVs are retained and what their characteristics are. Example output from `<prefix>.summary.tsv` file:

```
contig_id       plv_name        lineage   start    end      plv_length   gc      total_cds   n_hallmark   hallmarks                                                  plv_score   confidence   has_tir   boundary   tir_len   tir_identity   tsd_len   tsd_left   tsd_right   tsd_conservation
-------------   -------------   -------   ------   ------   ----------   -----   ---------   ----------   --------------------------------------------------------   ---------   ----------   -------   --------   -------   ------------   -------   --------   ---------   ----------------
N-K1855-C1788   rhinotPLV_001   PGVV      240      22642    22403        31.10   22          6            MCP,mCP,ATPase,endonuc,Laminin_G_3,Peptidase_S74           100         HIGH         true      TIR        272       98.90          4         ATGC       ATGC        PERFECT
N-K1855-C18     rhinotPLV_002   PGVV      484347   510051   25705        28.45   21          7            MCP,mCP,ATPase,YR,Laminin_G_3,Peptidase_S74,SF3_Helicase   100         HIGH         true      TIR        121       96.69          4         ATGT       ATGT        PERFECT
N-K1855-C2319   rhinotPLV_003   PGVV      5688     28089    22402        31.09   22          6            MCP,mCP,ATPase,endonuc,Laminin_G_3,Peptidase_S74           100         HIGH         true      TIR        272       99.27          4         ATGC       ATGC        PERFECT
N-K1855-C449    rhinotPLV_004   PGVV      360687   384149   23463        27.56   21          5            MCP,mCP,ATPase,Laminin_G_3,SF3_Helicase                    99          HIGH         true      TIR        1049      99.33          NA        NA         NA          NODETECT
N-K1855-C462    rhinotPLV_005   PGVV      173786   197908   24123        29.27   24          5            MCP,mCP,ATPase,Laminin_G_3,Peptidase_S74                   99          HIGH         true      TIR        225       99.56          NA        NA         NA          NODETECT
```

The summary file contains the following columns:
| Column | Description |
| :--- | :--- |
| `contig_id` | Contig or scaffold ID where the PLV region was identified. |
| `plv_name` | Unique identifier assigned to each identified PLV using the format `<prefix>PLV_number`. |
| `lineage` | Predicted evolutionary lineage of the identified PLV based on the DeepPLV lineage classification model. Supported lineage groups include GKS3-Chi, Near-PGVV, PGVV, SP, and Trimcaps. |
| `start` | 1-indexed starting coordinate of the identified PLV region within its corresponding contig. |
| `end` | 1-indexed ending coordinate of the identified PLV region within its corresponding contig. |
| `plv_length` | Total nucleotide length of the identified PLV region, expressed in base pairs (bp). |
| `gc` | GC content of the identified PLV nucleotide sequence, expressed as a percentage (%). |
| `total_cds` | Total number of predicted coding sequences (CDSs) identified within the PLV region. |
| `n_hallmark` | Number of PLV hallmark protein families identified within the predicted ORFs of the PLV region. |
| `hallmarks` | Comma-separated list of PLV hallmark protein families detected within the identified region. |
| `plv_score` | Biological evidence score assigned to the identified PLV, ranging from 0 to 100. |
| `confidence` | Categorical confidence level derived from the biological evidence score (`plv_score`): HIGH (≥90), MEDIUM (80–89), and LOW (≤79). |
| `has_tir` | Indicates whether terminal inverted repeats (TIRs) were detected at the boundaries of the identified PLV region. |
| `boundary` | Boundary type of the retained PLVs. |
| `tir_len` | Length of the identified terminal inverted repeat (TIR), expressed in base pairs (bp). |
| `tir_identity` | Percentage of nucleotide sequence identity between the two identified terminal inverted repeats. |
| `tsd_len` | Length of the target site duplication (TSD) identified at the left and right boundaries of the PLV insertion. |
| `tsd_left` | Nucleotide sequence of the detected target site duplication at the left boundary of the identified PLV region. |
| `tsd_right` | Nucleotide sequence of the corresponding target site duplication at the right boundary of the identified PLV region. |
| `tsd_conservation` | Describes the sequence conservation between the left and right target site duplications. |


Other output files are supportive files for downstream analysis. For example, if the user wants to build a phylogenetic tree, the user can use specific hallmark genes from the `marker/` directory.

If the user has already run the `DeepPLV end-to-end` module, it is not necessary to run the other modules. The PLV identification is already completed from this step.

### DeepPLV plot
This module creates a PLV ORF architecture and synteny visualization. By default, ORF architecture visualizations are in a PDF file (`rhinot.orf.pdf`)

![PLV ORF architecture](https://raw.githubusercontent.com/dedee95/DeepPLV/main/images/rhinot.orf.png)

The ORF architecture visualization contains several important pieces of information as follows:

![ORF structure](https://raw.githubusercontent.com/dedee95/DeepPLV/main/images/structure.orf.png)

Based on the retained PLVs, the user can also generate a synteny visualization using this module. First, the user must provide a `.txt` file containing a list of retained PLV names to generate a synteny visualization.

```
rhinotPLV_001
rhinotPLV_002
rhinotPLV_003
rhinotPLV_004
rhinotPLV_005
```

If the user provides a `.txt` file like the one above, DeepPLV plot will create synteny for `rhinotPLV_001` vs `rhinotPLV_002`, `rhinotPLV_002` vs `rhinotPLV_003`, etc. Then run the script with the `.txt` file.

```
DeepPLV plot DeepPLV_20261206/ -s synteny.txt
```

If the user did not specify the `-o` output directory, `DeepPLV plot` will write the synteny visualization within the `DeepPLV_20261206/` directory. The resulting synteny plot `<prefix>.synteny.pdf` looks as follows:

![synteny visualization](https://raw.githubusercontent.com/dedee95/DeepPLV/main/images/rhinot.synteny.png)


## PLV Hallmark Genes List
DeepPLV uses 15 common hallmark genes found in PLV but not specific to PLV. Among the 15 hallmark genes, only 3 are considered core PLV hallmarks: MCP, mCP, and ATPase. The other hallmarks act as additional supportive hallmarks. All hallmarks are collected from the PLV metagenome-assembled genome (MAG) from [Bellas & Sommaruga 2026](https://www.biorxiv.org/content/biorxiv/early/2026/06/19/2026.06.19.733378.full.pdf)

| Hallmark | Full name |
| :--- | :--- |
| `MCP` | Major capsid protein |
| `mCP` | Minor capsid protein |
| `ATPase` | DNA packaging ATPase |
| `endonuc` | Endonuclease |
| `MTase` | Methyltransferase |
| `pPolB` | Protein-primed family B DNA polymerase |
| `RVE` | Retroviral-like integrase |
| `Tet` | Tet-like dioxygenase |
| `Tlr6FP` | Tetrahymena long repeat 1 (Tlr1) protein 6F |
| `YR` | Tyrosine recombinase |
| `Lipase` | Lipase |
| `Laminin_G_3` | Laminin G-like domain-containing protein |
| `Peptidase_S74` | Peptidase family S74 protein |
| `SF3_Helicase` | Superfamily 3 helicase |
| `VLTF3` | Viral late transcription factor 3 |

## Citing DeepPLV
DeepPLV manuscripts are currently in preparation. If you use this software in your publication, please cite using the following style.

> *DeepPLV: A Hybrid Deep Learning and Hallmark Guided Polinton-like Virus (PLV) Identification in Eukaryotic Genomes. 2026. https://github.com/dedee95/DeepPLV*
