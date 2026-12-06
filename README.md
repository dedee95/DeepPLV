# Robust Polinton-like Virus (PLV) Identification with DeepPLV
![DeepPLV version](https://img.shields.io/badge/Version-1.0.0-0a7f5a?style=flat-square)
![Python Version](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![GPL v3 license](https://img.shields.io/badge/License-GPLv3-yellow.svg)
![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macOS-orange.svg)

<img src="images/DeepPLV.logo.png" alt="DeepPLV logo" width="400">

DeepPLV is a tool to identify Polinton-like virus (PLV) insertion in eukaryotic genome assemblies. DeepPLV integrates Deep Neural Networks and hallmark profile hidden Markov model (HMM) search for robust PLV identification.

## Table of Contents
   

## Getting Started
Currently DeepPLV only tested on Linux (Ubuntu and CentOS). We're still working to test DeepPLV on MacOS. Only manual instalization are avaiable for DeepPLV. In the future conda instalization will be avaiable.

To install DeepPLV, clone this repository or download a specific released package. 
```
git clone https://github.com/dedee95/DeepPLV.git
cd DeepPLV
```

Install these depedencies before using DeepPLV:
- pyfastx
- pyhmmer
- pyrodigal
- pytorch
- BLAST+



## Quick Usage Guide
Currently, DeepPLV contain 5 independent modules. To check whether all depedencies are successfully installed, user can type `DeepPLV -h'. If it show the help message, all depedencies were succesfully install and DeepPLV is ready to use.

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
Additional database (Pfam and NCBI PGAP) should be downloaded for PLV's ORF annotation. This step is optional, user can skip it in case there no enough space avaialble. To download the database, user can just type `DeepPLV download`. This stype might took 5-10 minutes depend on the user internet bandwith. 

Otherwise user can also download and extract the additional database manually then move to the same directory with PLV hallmark HMM and DeepPLV model weights.
```
wget https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz
wget https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.HMM.tgz
wget https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.tsv
```

### DeepPLV end-to-end 
Inpired by [geNomad](https://github.com/apcamargo/genomad/), this module perform end to end PLV identification in eukaryotic genome assembly. To see all parameter in this module, user can type `DeepPLV end-to-end -h`
```
Usage: DeepPLV end-to-end <genome.fa> -db <database> [OPTIONS]

Mandatory:
  -db, --db           Database directory containing the PLV HMM profiles and model checkpoint
  genome              Specify eukaryotic genome in FASTA file (.gz is accepted)

Optionals:
  -p, --prefix PREFIX      Output and PLV identifier prefix  [default: DeepPLV]
  -o, --outdir DIR         Result directory                  [default: ./DeepPLV_YYYYMMDD]
  -g, --gff FILE           Host GFF/GFF3/GTF annotation
  -t, --threads INT        Identification CPU/HMMER threads  [default: 4]
  -h, --help               Show this help message and exit
```

We already prepare a small genome to test whether DeepPLV already work properly or not. This is a genome from a protist (Rhinomonas nottbecki) sequenceed by [Bulzu et al. 2025](https://link.springer.com/article/10.1186/s40168-025-02148-0). 

```
DeepPLV end-to-end test/Rhinomonas_nottbecki.fa.gz -p rhinot -t 10
```

By default, this module will generate following file if there is a PLV insertion.

```
DeepPLV_20261206/
├── classification/     | PLV lineages classification details
├── marker/             | Extracted protein sequence from hallmark genes
├── rhinot.func.tsv     | Functional annotation file
├── rhinot.orf.pdf      | PLV ORF architecture visualization
├── rhinot.plv.cds      | CDS sequence of each retained PLV
├── rhinot.plv.fna      | Nucleotide sequence of each retained PLV
├── rhinot.plv.gff3     | Annotation file of each retained PLV
├── rhinot.plv.pep      | Protein sequence of each retained PLV
├── rhinot.summary.tsv  | Summary information of each retained PLV
└── run.log             | Detail running log information
```

The most important file to take a look first is `<prefix>.summary.tsv`. User must read those file first to see how many retained PLV and what the characteristics of retained PLV. Example output from `<prefix>.summary.tsv` file:

```
contig_id       plv_name        lineage   start    end      plv_length   gc      total_cds   n_hallmark   hallmarks                                                  plv_score   confidence   has_tir   boundary   tir_len   tir_identity   tsd_len   tsd_left   tsd_right   tsd_conservation
-------------   -------------   -------   ------   ------   ----------   -----   ---------   ----------   --------------------------------------------------------   ---------   ----------   -------   --------   -------   ------------   -------   --------   ---------   ----------------
N-K1855-C1788   rhinotPLV_001   PGVV      240      22642    22403        31.10   22          6            MCP,mCP,ATPase,endonuc,Laminin_G_3,Peptidase_S74           100         HIGH         true      TIR        272       98.90          4         ATGC       ATGC        PERFECT
N-K1855-C18     rhinotPLV_002   PGVV      484347   510051   25705        28.45   21          7            MCP,mCP,ATPase,YR,Laminin_G_3,Peptidase_S74,SF3_Helicase   100         HIGH         true      TIR        121       96.69          4         ATGT       ATGT        PERFECT
N-K1855-C2319   rhinotPLV_003   PGVV      5688     28089    22402        31.09   22          6            MCP,mCP,ATPase,endonuc,Laminin_G_3,Peptidase_S74           100         HIGH         true      TIR        272       99.27          4         ATGC       ATGC        PERFECT
N-K1855-C449    rhinotPLV_004   PGVV      360687   384149   23463        27.56   21          5            MCP,mCP,ATPase,Laminin_G_3,SF3_Helicase                    99          HIGH         true      TIR        1049      99.33          NA        NA         NA          NODETECT
N-K1855-C462    rhinotPLV_005   PGVV      173786   197908   24123        29.27   24          5            MCP,mCP,ATPase,Laminin_G_3,Peptidase_S74                   99          HIGH         true      TIR        225       99.56          NA        NA         NA          NODETECT
```

The summary file contain the following columns:
- `contig_id`: Contig or scaffold id where the PLV region was identified.
- `contig_id`: Unique identifier assigned to each identified PLV using these format `<prefix>PLV_number`
- `lineage`: Predicted evolutionary lineage of the identified PLV based on the DeepPLV lineage classification model. Supported lineage group include: GKS3-Chi, Near-PGVV, PGVV, SP, and Trimcaps.
- `start`: 1-indexed starting coordinate of the identified PLV region within its corresponding contig.
- `end`: 1-indexed ending coordinate of the identified PLV region within its corresponding contig.
- `plv_length`: Total nucleotide length of the identified PLV region, expressed in base pairs (bp).
- `gc`: GC content of the identified PLV nucleotide sequence, expressed as a percentage (%)
- `total_cds`: Total number of predicted coding sequences (CDSs) identified within the PLV region.
- `n_hallmark`: Number of PLV hallmark protein families identified within the predicted ORFs of the PLV region
- `hallmarks`: Comma-separated list of PLV hallmark protein families detected within the identified region.
- `plv_score`: Biological evidence score assigned to the identified PLV, ranging from 0 to 100.
- `confidence`: Categorical confidence level derived from the biological evidence score (plv_score). High ≥ 90, Medium 80–89, and Low ≤ 79.
- `has_tir`: Indicates whether terminal inverted repeats (TIRs) were detected at the boundaries of the identified PLV region.
- `boundary`: Boundary type of the retained PLVs.
- `tir_len`: Length of the identified terminal inverted repeat (TIR), expressed in base pairs (bp).
- `tir_identity`: Percentage of nucleotide sequence identity between the two identified terminal inverted repeats.
- `tsd_len`: Length of the target site duplication (TSD) identified at the left and right boundaries of the PLV insertion.
- `tsd_left`: Nucleotide sequence of the detected target site duplication at the left boundary of the identified PLV region.
- `tsd_right`: Nucleotide sequence of the corresponding target site duplication at the right boundary of the identified PLV region.
- `tsd_conservation`: Describes the sequence conservation between the left and right target site duplications.

Other output file are supportive file for further downstream analysis. For example if user want to build a phylogenetic tree, user can use specific hallmark genes from `marker/` directory.

If user already run `DeepPLV end-to-end` module, is not necessary to run the other modules. The PLV identification is already completed from this step.

### DeepPLV plot
This module is the one who responsible to make an PLV ORF architecture and synteny visualization. By default, ORF architecture visualization are in `.PDF` file:

![PLV ORF architecture](images/rhinot.orf.png)

The ORF architecture visualization contain several important information as follows:

![ORF structure](images/structure.orf.png)

Based on the retained PLVs, user also can also generate a synteny visualization using this module. First, user must provide a `.txt` file that contain a retained PLV name list to make a synteny.

```
rhinotPLV_001
rhinotPLV_002
rhinotPLV_003
rhinotPLV_004
rhinotPLV_005
```
If user provide a `.txt` file like above, DeepPLV plot will create a synteny for rhinotPLV_001 vs rhinotPLV_002, rhinotPLV_002 vs rhinotPLV_003, etc. Then run the script with the .txt file.

```
DeepPLV plot DeepPLV_20261206/ -s synteny.txt
```

If user didn't specify `-o` output directory, DeepPLV plot will write the synteny visualization within DeepPLV_20261206/ directory. The resulting synteny plot `<prefix>.synteny.pdf` look as follow:

![synteny visualization](images/rhinot.synteny.png)

## Frequently asked questions (FAQs)

