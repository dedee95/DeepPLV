//! Unified native `DeepPLV` CLI supporting all 5 modules:
//! `end-to-end`, `scan`, `plot`, `classify`, and `download`.

mod download;

use chrono::Local;
use deepplv_core::classify::{merge_lineage, run_classify, ClassifyConfig};
use deepplv_core::scan::{run_scan, ScanConfig};
use deepplv_core::{
    expand_tilde, resolve_database_dir, validate_core_database, Defaults, VERSION,
};
use deepplv_nn::DevicePreference;
use deepplv_plot::{run_plot, PlotConfig};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
DeepPLV: A hybrid deep learning and hallmark guided PLV identification in eukaryotic genomes

Usage: DeepPLV <modules> [options]

Modules:
end-to-end   End-to-end robust PLV identification.
scan         Identify PLV in eukaryotic genome assembly.
plot         Generate ORF architecture and synteny plot.
classify     Classify retained PLVs by their lineage.
download     Download and extract additional database.

Use DeepPLV <module> -h for detailed help message of each module.
";

const END_TO_END_USAGE: &str = "\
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
";

const SCAN_USAGE: &str = "\
DeepPLV scan v1.1.0 - Identify PLV in eukaryotic genome assembly.

Usage: DeepPLV scan <genome.fa> [OPTIONS]

Mandatory:
  genome                   Specify eukaryotic genome in FASTA file (.gz is accepted)

Optionals:
  -db, --db DIR            Database directory containing HMM profiles and weights  [default: auto-detect]
  -p, --prefix PREFIX      Prefix for output files and PLV identifiers             [default: DeepPLV]
  -o, --outdir DIR         Specify output directory name                           [default: ./DeepPLV_YYYYMMDD]
  -t, --threads INT        Specify CPU threads for this task                       [default: 4]
  -g, --gff FILE           Host eukaryotic GFF/GFF3/GTF gene annotation file       [default: none]
  --device MODE            Inference device: auto, cpu, cuda:N, metal:N            [default: auto]
  --version                Show the DeepPLV version and exit
  -h, --help               Show this help message and exit
";

const CLASSIFY_USAGE: &str = "\
DeepPLV classify - Classify retained PLVs by their lineage.

Usage: DeepPLV classify <DeepPLV_results> [OPTIONS]

Mandatory:
  directory                DeepPLV output directory

Optionals:
  -db, --db DIR            Database directory containing weights and SVM bundle    [default: auto-detect]
  -p, --prefix PREFIX      Prefix used by DeepPLV                                  [default: detect automatically]
  -o, --outdir DIR         Classification output directory                         [default: <results>/classification]
  -t, --threads INT        CPU threads for inference                               [default: 4]
  --batch-size INT         Embedding inference batch size                          [default: 8]
  --min-confidence FLOAT   Minimum top-class probability (%)                       [default: 60]
  --ambiguous-margin FLOAT Minimum top-two probability gap (percentage points)     [default: 30]
  --device MODE            Inference device: auto, cpu, cuda:N, metal:N            [default: auto]
  -h, --help               Show this help message and exit
";

const PLOT_USAGE: &str = "\
DeepPLV plot - Generate ORF architecture and synteny plot.

Usage: DeepPLV plot <DeepPLV_results> [OPTIONS]

Input:
  directory                DeepPLV output directory containing *.summary.tsv and GFF3 files

Options:
  -p, --prefix PREFIX      Prefix for generated output files                       [default: detect automatically]
  -o, --outdir DIR         Specify output directory                                [default: input directory]
  -s, --synteny FILE       Text file specifying PLVs to compare                    [default: none]
  -e, --evalue FLOAT       Maximum BLASTP E-value                                  [default: 1e-5]
  --min-identity FLOAT     Minimum amino-acid identity (%)                         [default: 30]
  --min-coverage FLOAT     Minimum query AND subject coverage (%)                  [default: 50]
  --max-gap INT            Maximum intervening ORFs between anchors                [default: 5]
  --min-anchors INT        Minimum reciprocal anchors per collinear block          [default: 2]
  --pairing MODE           Compare adjacent IDs or all pairs                       [default: adjacent]
  -t, --threads INT        BLASTP threads per pair                                 [default: 1]
  -h, --help               Show this help message and exit
";

const DOWNLOAD_USAGE: &str = "\
Usage: DeepPLV download [-h|--help]

Download and install the DeepPLV model, Pfam-A and PGAP databases.
";

fn parse_device(s: &str) -> Result<DevicePreference, String> {
    let lower = s.trim().to_ascii_lowercase();
    if lower == "auto" {
        return Ok(DevicePreference::Auto);
    }
    if lower == "cpu" {
        return Ok(DevicePreference::Cpu);
    }
    if let Some(rest) = lower.strip_prefix("cuda") {
        let idx = rest
            .strip_prefix(':')
            .unwrap_or("0")
            .parse::<usize>()
            .map_err(|_| format!("Invalid CUDA device specifier: {s}"))?;
        return Ok(DevicePreference::Cuda(idx));
    }
    if let Some(rest) = lower.strip_prefix("metal") {
        let idx = rest
            .strip_prefix(':')
            .unwrap_or("0")
            .parse::<usize>()
            .map_err(|_| format!("Invalid Metal device specifier: {s}"))?;
        return Ok(DevicePreference::Metal(idx));
    }
    if let Ok(idx) = lower.parse::<usize>() {
        return Ok(DevicePreference::Cuda(idx));
    }
    Err(format!(
        "Invalid --device '{s}'; expected auto, cpu, cuda[:N], or metal[:N]"
    ))
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if let Some((_, val)) = args[*i].split_once('=') {
        return Ok(val);
    }
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Option {flag} requires a value"))
}

fn parse_scan_args(args: &[String], usage: &str) -> Result<Option<ScanConfig>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{usage}");
        return Ok(None);
    }
    if args.iter().any(|a| a == "--version") {
        println!("DeepPLV {VERSION}");
        return Ok(None);
    }

    let mut genome: Option<PathBuf> = None;
    let mut db: Option<PathBuf> = None;
    let mut gff: Option<PathBuf> = None;
    let mut prefix = "DeepPLV".to_string();
    let mut outdir: Option<PathBuf> = None;
    let mut threads = 4usize;
    let mut device = DevicePreference::Auto;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let flag = a.split('=').next().unwrap_or(a);
        match flag {
            "-db" | "--db" => {
                db = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?)));
            }
            "-g" | "--gff" => {
                gff = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?)));
            }
            "-p" | "--prefix" => {
                prefix = next_val(args, &mut i, flag)?.to_string();
            }
            "-o" | "--outdir" => {
                outdir = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?)));
            }
            "-t" | "--threads" => {
                threads = next_val(args, &mut i, flag)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid integer for -t/--threads".to_string())?;
            }
            "--device" => {
                device = parse_device(next_val(args, &mut i, flag)?)?;
            }
            s if s.starts_with('-') => {
                return Err(format!("Unknown option: {s}"));
            }
            pos => {
                if genome.is_some() {
                    return Err(format!("Unexpected extra positional argument: {pos}"));
                }
                genome = Some(expand_tilde(Path::new(pos)));
            }
        }
        i += 1;
    }

    let genome = genome.ok_or("Missing required argument: <genome.fa>")?;
    let db = resolve_database_dir(db)?;
    Ok(Some(ScanConfig {
        genome,
        db,
        gff,
        prefix,
        outdir,
        threads,
        device,
        defaults: Defaults::default(),
    }))
}

fn run_end_to_end(args: &[String]) -> Result<(), String> {
    let Some(mut scan_cfg) = parse_scan_args(args, END_TO_END_USAGE)? else {
        return Ok(());
    };
    let db_resolved = std::fs::canonicalize(&scan_cfg.db)
        .map_err(|_| format!("End-to-end database check failed: directory not found: {}", scan_cfg.db.display()))?;
    validate_core_database(&db_resolved)
        .map_err(|e| format!("End-to-end database check failed: {e}"))?;
    scan_cfg.db = db_resolved.clone();

    let outdir = scan_cfg
        .outdir
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("DeepPLV_{}", Local::now().format("%Y%m%d"))));
    scan_cfg.outdir = Some(outdir.clone());

    let res = run_scan(&scan_cfg)?;
    let outdir_abs = std::fs::canonicalize(&res.outdir).unwrap_or(res.outdir);
    let summary = outdir_abs.join(format!("{}.summary.tsv", scan_cfg.prefix));

    if !summary.is_file() || std::fs::metadata(&summary).map(|m| m.len()).unwrap_or(0) == 0 {
        if outdir_abs.join("No_PLV.log").is_file() {
            println!("No retained PLVs or candidate PLVs were found. Plotting and classification were skipped.");
            return Ok(());
        }
        return Err(format!(
            "DeepPLV scan completed without a summary file: {}",
            summary.display()
        ));
    }

    let mut plot_cfg = PlotConfig::default();
    plot_cfg.directory = outdir_abs.clone();
    plot_cfg.prefix = Some(scan_cfg.prefix.clone());
    run_plot(&plot_cfg)?;

    let classify_cfg = ClassifyConfig {
        results: outdir_abs.clone(),
        db: db_resolved,
        prefix: Some(scan_cfg.prefix.clone()),
        outdir: None,
        threads: scan_cfg.threads,
        batch_size: 8,
        min_confidence: 60.0,
        ambiguous_margin: 30.0,
        device: scan_cfg.device,
    };
    let classified_tsv = run_classify(&classify_cfg)?;
    merge_lineage(&summary, &classified_tsv)
        .map_err(|e| format!("Could not add lineage to summary.tsv: {e}"))?;

    println!(
        "End-to-end analysis completed. Results: {}",
        outdir_abs.display()
    );
    Ok(())
}

fn run_classify_cmd(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{CLASSIFY_USAGE}");
        return Ok(());
    }
    let mut results: Option<PathBuf> = None;
    let mut db: Option<PathBuf> = None;
    let mut prefix: Option<String> = None;
    let mut outdir: Option<PathBuf> = None;
    let mut threads = 4usize;
    let mut batch_size = 8usize;
    let mut min_confidence = 60.0f64;
    let mut ambiguous_margin = 30.0f64;
    let mut device = DevicePreference::Auto;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let flag = a.split('=').next().unwrap_or(a);
        match flag {
            "-db" | "--db" => db = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?))),
            "-p" | "--prefix" => prefix = Some(next_val(args, &mut i, flag)?.to_string()),
            "-o" | "--outdir" => outdir = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?))),
            "-t" | "--threads" => {
                threads = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --threads")?;
            }
            "--batch-size" => {
                batch_size = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --batch-size")?;
            }
            "--min-confidence" => {
                min_confidence = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid float for --min-confidence")?;
            }
            "--ambiguous-margin" => {
                ambiguous_margin = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid float for --ambiguous-margin")?;
            }
            "--device" => device = parse_device(next_val(args, &mut i, flag)?)?,
            s if s.starts_with('-') => return Err(format!("Unknown option: {s}")),
            pos => {
                if results.is_some() {
                    return Err(format!("Unexpected extra positional argument: {pos}"));
                }
                results = Some(expand_tilde(Path::new(pos)));
            }
        }
        i += 1;
    }
    let results = results.ok_or("Missing required argument: <DeepPLV_results>")?;
    let db = resolve_database_dir(db)?;
    let cfg = ClassifyConfig {
        results,
        db,
        prefix,
        outdir,
        threads,
        batch_size,
        min_confidence,
        ambiguous_margin,
        device,
    };
    run_classify(&cfg)?;
    Ok(())
}

fn run_plot_cmd(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{PLOT_USAGE}");
        return Ok(());
    }
    let mut cfg = PlotConfig::default();
    let mut dir: Option<PathBuf> = None;
    let mut tuning_requested = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let flag = a.split('=').next().unwrap_or(a);
        match flag {
            "-p" | "--prefix" => cfg.prefix = Some(next_val(args, &mut i, flag)?.to_string()),
            "-o" | "--outdir" | "--output" => {
                cfg.outdir = Some(expand_tilde(Path::new(next_val(args, &mut i, flag)?)))
            }
            "-s" | "--synteny" => {
                let p = expand_tilde(Path::new(next_val(args, &mut i, flag)?));
                if p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .as_deref()
                    != Some("txt")
                {
                    return Err(
                        "The -s/--synteny option requires a .txt file; please specify a .txt file."
                            .into(),
                    );
                }
                if !p.is_file() {
                    return Err(format!("Synteny selection file does not exist: {}", p.display()));
                }
                cfg.synteny = Some(p);
            }
            "-e" | "--evalue" => {
                tuning_requested = true;
                cfg.evalue = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid float for --evalue")?;
            }
            "--min-identity" => {
                tuning_requested = true;
                cfg.min_identity = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid float for --min-identity")?;
            }
            "--min-coverage" => {
                tuning_requested = true;
                cfg.min_coverage = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid float for --min-coverage")?;
            }
            "--max-gap" => {
                tuning_requested = true;
                cfg.max_gap = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --max-gap")?;
            }
            "--min-anchors" => {
                tuning_requested = true;
                cfg.min_anchors = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --min-anchors")?;
            }
            "--pairing" => {
                tuning_requested = true;
                let v = next_val(args, &mut i, flag)?;
                if v != "adjacent" && v != "all" {
                    return Err("--pairing must be 'adjacent' or 'all'".into());
                }
                cfg.pairing = v.to_string();
            }
            "-t" | "--threads" => {
                tuning_requested = true;
                cfg.threads = next_val(args, &mut i, flag)?
                    .parse()
                    .map_err(|_| "Invalid integer for --threads")?;
            }
            s if s.starts_with('-') => return Err(format!("Unknown option: {s}")),
            pos => {
                if dir.is_some() {
                    return Err(format!("Unexpected extra positional argument: {pos}"));
                }
                dir = Some(expand_tilde(Path::new(pos)));
            }
        }
        i += 1;
    }

    cfg.directory = dir.ok_or("DeepPLV output directory is required")?;
    if tuning_requested && cfg.synteny.is_none() {
        return Err("Synteny thresholds require -s/--synteny FILE".into());
    }
    if cfg.evalue <= 0.0 {
        return Err("--evalue must be positive".into());
    }
    if !(0.0..=100.0).contains(&cfg.min_identity) {
        return Err("--min-identity must be between 0 and 100".into());
    }
    if !(cfg.min_coverage > 0.0 && cfg.min_coverage <= 100.0) {
        return Err("--min-coverage must be greater than 0 and at most 100".into());
    }
    if cfg.min_anchors < 2 {
        return Err("--min-anchors must be at least 2".into());
    }
    if cfg.threads < 1 {
        return Err("--threads must be at least 1".into());
    }
    run_plot(&cfg)
}

fn run_download_cmd(args: &[String]) -> Result<(), String> {
    if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
        print!("{DOWNLOAD_USAGE}");
        return Ok(());
    }
    if !args.is_empty() {
        eprint!("{DOWNLOAD_USAGE}");
        return Err("DeepPLV download does not accept additional parameters.".into());
    }
    download::run_download()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args[0] == "-v" || args[0] == "--version" {
        println!("DeepPLV {VERSION}");
        return ExitCode::SUCCESS;
    }

    let module = args[0].as_str();
    let rest = &args[1..];
    let res = match module {
        "end-to-end" => run_end_to_end(rest),
        "scan" => match parse_scan_args(rest, SCAN_USAGE) {
            Ok(Some(cfg)) => run_scan(&cfg).map(|_| ()),
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        },
        "classify" => run_classify_cmd(rest),
        "plot" => run_plot_cmd(rest),
        "download" => run_download_cmd(rest),
        other => {
            eprintln!("[ERROR] Unknown module or option: {other}");
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("[ERROR] {msg}");
            ExitCode::from(1)
        }
    }
}
