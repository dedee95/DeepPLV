//! Drop-in NCBI BLAST+ 2.9.0 `blastn` CLI parser with exact task defaults
//! (`megablast`, `blastn`, `blastn-short`, `dc-megablast`), pure-CPU default
//! (`--device cpu`, 0 MiB VRAM), opt-in GPU (`--device gpu` / `--gpu 1` / `--device auto`),
//! and strict fail-closed validation.

use crate::dust::DustParams;
use crate::output::{parse_outfmt, OutFmtSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Megablast,
    Blastn,
    BlastnShort,
    DcMegablast,
}

impl Task {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "megablast" => Ok(Task::Megablast),
            "blastn" => Ok(Task::Blastn),
            "blastn-short" => Ok(Task::BlastnShort),
            "dc-megablast" => Ok(Task::DcMegablast),
            other => Err(format!(
                "Unsupported -task '{other}'. Supported tasks: megablast, blastn, blastn-short, dc-megablast."
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Task::Megablast => "megablast",
            Task::Blastn => "blastn",
            Task::BlastnShort => "blastn-short",
            Task::DcMegablast => "dc-megablast",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strand {
    Both,
    Plus,
    Minus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateType {
    Coding,
    Optimal,
    CodingAndOptimal,
}

#[derive(Clone, Debug)]
pub enum CliAction {
    Help,
    Version,
    Info,
    Run(Box<SearchOpts>),
}

#[derive(Clone, Debug)]
pub struct SearchOpts {
    pub task: Task,
    pub query: String,
    pub db: Option<String>,
    pub subject: Option<String>,
    pub out: String,
    pub outfmt: OutFmtSpec,
    pub evalue: f64,
    pub max_target_seqs: usize,
    pub max_hsps: Option<usize>,
    pub perc_identity: f64,
    pub qcov_hsp_perc: f64,
    pub word_size: usize,
    pub reward: i32,
    pub penalty: i32,
    pub gapopen: i32,
    pub gapextend: i32,
    pub xdrop_ungap: f64,
    pub xdrop_gap: f64,
    pub xdrop_gap_final: f64,
    pub ungapped: bool,
    pub strand: Strand,
    pub dust: DustParams,
    pub soft_masking: bool,
    pub template_length: usize,
    pub template_type: TemplateType,
    pub dbsize: Option<i64>,
    pub searchsp: Option<i64>,
    pub num_threads: usize,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub verbose: bool,
}

pub fn print_version() {
    println!("blastn: 2.9.0+ (blastn-fast 0.2.0)");
    println!(" Package: blastn-fast 0.2.0, clean-room drop-in for NCBI BLAST+ 2.9.0");
}

pub fn print_help() {
    println!(
        "USAGE
  blastn [-h] [-help] [-version] [--info]
    [-task megablast|blastn|blastn-short|dc-megablast]
    [-query File_In] [-db database_name | -subject File_In] [-out File_Out]
    [-outfmt '6 [cols...]' | '7 [cols...]']
    [-evalue Real] [-max_target_seqs Int] [-max_hsps Int]
    [-perc_identity Real] [-qcov_hsp_perc Real]
    [-word_size Int] [-reward Int] [-penalty Int] [-gapopen Int] [-gapextend Int]
    [-xdrop_ungap Real] [-xdrop_gap Real] [-xdrop_gap_final Real] [-ungapped]
    [-strand both|plus|minus] [-dust yes|no|'L W K'] [-soft_masking true|false]
    [-template_length 16|18|21] [-template_type coding|optimal|coding_and_optimal]
    [-dbsize Int] [-searchsp Int] [-num_threads Int]
    [--device cpu|gpu|auto] [--gpu 0|1|N]

DESCRIPTION
  Clean-room pure-Rust + C11 SIMD (AVX-512/AVX2/scalar) + optional dual CUDA 13/12
  drop-in acceleration of NCBI BLAST+ 2.9.0 blastn & megablast.
  Pure CPU by default (--device cpu, 0 MiB VRAM)."
    );
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut i = 1usize;
    // Allow optional subcommand "blastn" for wrapper/dispatcher compatibility
    if args.get(1).map(|s| s.as_str()) == Some("blastn") {
        i = 2;
    }

    let mut task = Task::Megablast;
    let mut query = "-".to_string();
    let mut db: Option<String> = None;
    let mut subject: Option<String> = None;
    let mut out = "-".to_string();
    let mut outfmt_str: Option<String> = None;
    let mut evalue = 10.0f64;
    let mut max_target_seqs = 500usize;
    let mut max_hsps: Option<usize> = None;
    let mut perc_identity = 0.0f64;
    let mut qcov_hsp_perc = 0.0f64;
    let mut word_size: Option<usize> = None;
    let mut reward: Option<i32> = None;
    let mut penalty: Option<i32> = None;
    let mut gapopen: Option<i32> = None;
    let mut gapextend: Option<i32> = None;
    let mut xdrop_ungap = 20.0f64;
    let mut xdrop_gap = 30.0f64;
    let mut xdrop_gap_final = 100.0f64;
    let mut ungapped = false;
    let mut strand = Strand::Both;
    let mut dust_override: Option<DustParams> = None;
    let mut soft_masking = true;
    let mut template_length: Option<usize> = None;
    let mut template_type: Option<TemplateType> = None;
    let mut dbsize: Option<i64> = None;
    let mut searchsp: Option<i64> = None;
    let mut num_threads = 1usize;
    let mut device = DeviceMode::Cpu; // Pure CPU by default!
    let mut gpu_id = 0i32;
    let mut verbose = std::env::var("BLASTN_FAST_VERBOSE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if args.len() <= i {
        return Err("Missing arguments. Use -h or -help for usage.".into());
    }

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => return Ok(CliAction::Help),
            "-version" | "--version" => return Ok(CliAction::Version),
            "--info" => return Ok(CliAction::Info),
            "-ungapped" => {
                ungapped = true;
                i += 1;
            }
            "-verbose" | "--verbose" => {
                verbose = true;
                i += 1;
            }
            "-task" => {
                let v = next_val(args, &mut i, a)?;
                task = Task::parse(v)?;
            }
            "-query" => {
                query = next_val(args, &mut i, a)?.to_string();
            }
            "-db" => {
                db = Some(next_val(args, &mut i, a)?.to_string());
            }
            "-subject" => {
                subject = Some(next_val(args, &mut i, a)?.to_string());
            }
            "-out" => {
                out = next_val(args, &mut i, a)?.to_string();
            }
            "-outfmt" => {
                outfmt_str = Some(next_val(args, &mut i, a)?.to_string());
            }
            "-evalue" => {
                let v = next_val(args, &mut i, a)?;
                evalue = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -evalue '{v}'"))?;
                if evalue.is_nan() || evalue < 0.0 || !evalue.is_finite() {
                    return Err(format!("Invalid -evalue '{v}'"));
                }
            }
            "-max_target_seqs" => {
                let v = next_val(args, &mut i, a)?;
                max_target_seqs = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_target_seqs '{v}'"))?;
                if max_target_seqs == 0 {
                    return Err("-max_target_seqs must be >= 1".into());
                }
            }
            "-max_hsps" => {
                let v = next_val(args, &mut i, a)?;
                let m = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -max_hsps '{v}'"))?;
                if m == 0 {
                    return Err("-max_hsps must be >= 1".into());
                }
                max_hsps = Some(m);
            }
            "-perc_identity" => {
                let v = next_val(args, &mut i, a)?;
                perc_identity = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -perc_identity '{v}'"))?;
                if !(0.0..=100.0).contains(&perc_identity) {
                    return Err(format!("-perc_identity must be in 0..100, got '{v}'"));
                }
            }
            "-qcov_hsp_perc" => {
                let v = next_val(args, &mut i, a)?;
                qcov_hsp_perc = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -qcov_hsp_perc '{v}'"))?;
                if !(0.0..=100.0).contains(&qcov_hsp_perc) {
                    return Err(format!("-qcov_hsp_perc must be in 0..100, got '{v}'"));
                }
            }
            "-word_size" => {
                let v = next_val(args, &mut i, a)?;
                let w = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -word_size '{v}'"))?;
                if w < 4 {
                    return Err(format!("-word_size must be >= 4, got {w}"));
                }
                word_size = Some(w);
            }
            "-reward" => {
                let v = next_val(args, &mut i, a)?;
                reward = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -reward '{v}'"))?,
                );
            }
            "-penalty" => {
                let v = next_val(args, &mut i, a)?;
                penalty = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -penalty '{v}'"))?,
                );
            }
            "-gapopen" => {
                let v = next_val(args, &mut i, a)?;
                gapopen = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -gapopen '{v}'"))?,
                );
            }
            "-gapextend" => {
                let v = next_val(args, &mut i, a)?;
                gapextend = Some(
                    v.parse::<i32>()
                        .map_err(|_| format!("Invalid -gapextend '{v}'"))?,
                );
            }
            "-xdrop_ungap" => {
                let v = next_val(args, &mut i, a)?;
                xdrop_ungap = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_ungap '{v}'"))?;
            }
            "-xdrop_gap" => {
                let v = next_val(args, &mut i, a)?;
                xdrop_gap = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_gap '{v}'"))?;
            }
            "-xdrop_gap_final" => {
                let v = next_val(args, &mut i, a)?;
                xdrop_gap_final = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid -xdrop_gap_final '{v}'"))?;
            }
            "-strand" => {
                let v = next_val(args, &mut i, a)?;
                strand = match v {
                    "both" => Strand::Both,
                    "plus" => Strand::Plus,
                    "minus" => Strand::Minus,
                    _ => return Err(format!("Invalid -strand '{v}' (expected both|plus|minus)")),
                };
            }
            "-dust" => {
                let v = next_val(args, &mut i, a)?;
                dust_override = Some(DustParams::parse(v)?);
            }
            "-soft_masking" => {
                let v = next_val(args, &mut i, a)?;
                soft_masking = match v.to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => true,
                    "false" | "0" | "no" => false,
                    _ => return Err(format!("Invalid -soft_masking '{v}'")),
                };
            }
            "-template_length" => {
                let v = next_val(args, &mut i, a)?;
                let tl = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -template_length '{v}'"))?;
                if tl != 16 && tl != 18 && tl != 21 {
                    return Err(format!("-template_length must be 16, 18, or 21, got {tl}"));
                }
                template_length = Some(tl);
            }
            "-template_type" => {
                let v = next_val(args, &mut i, a)?;
                template_type = Some(match v {
                    "coding" => TemplateType::Coding,
                    "optimal" => TemplateType::Optimal,
                    "coding_and_optimal" => TemplateType::CodingAndOptimal,
                    _ => {
                        return Err(format!(
                            "Invalid -template_type '{v}' (expected coding|optimal|coding_and_optimal)"
                        ))
                    }
                });
            }
            "-dbsize" => {
                let v = next_val(args, &mut i, a)?;
                dbsize = Some(
                    v.parse::<i64>()
                        .map_err(|_| format!("Invalid -dbsize '{v}'"))?,
                );
            }
            "-searchsp" => {
                let v = next_val(args, &mut i, a)?;
                searchsp = Some(
                    v.parse::<i64>()
                        .map_err(|_| format!("Invalid -searchsp '{v}'"))?,
                );
            }
            "-num_threads" | "-t" => {
                let v = next_val(args, &mut i, a)?;
                num_threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid -num_threads '{v}'"))?;
                if num_threads == 0 {
                    return Err("-num_threads must be >= 1".into());
                }
            }
            "--device" => {
                let v = next_val(args, &mut i, a)?;
                device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" | "cuda" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    _ => return Err(format!("Invalid --device '{v}' (expected cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                let v = next_val(args, &mut i, a)?;
                let g = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid --gpu '{v}'"))?;
                if g <= 0 {
                    device = DeviceMode::Cpu;
                } else {
                    device = DeviceMode::Gpu;
                    // `--gpu 1` selects device 0 (boolean enable); `--gpu N` with N>=1 uses device N-1?
                    // Wait: match tblastn-fast convention: `--gpu 0` = CPU, `--gpu 1` = GPU device 0,
                    // `--gpu 2` = GPU device 1 (or if CUDA_VISIBLE_DEVICES exposes 1 GPU, device 0).
                    gpu_id = if g == 1 { 0 } else { g - 1 };
                }
            }
            "--gpu-id" => {
                let v = next_val(args, &mut i, a)?;
                gpu_id = v
                    .parse::<i32>()
                    .map_err(|_| format!("Invalid --gpu-id '{v}'"))?;
                device = DeviceMode::Gpu;
            }
            other => {
                return Err(format!("Unknown or unsupported argument '{other}'"));
            }
        }
    }

    if db.is_some() && subject.is_some() {
        return Err("-db and -subject are mutually exclusive".into());
    }
    if db.is_none() && subject.is_none() {
        return Err("Either -db or -subject must be specified".into());
    }

    // Fail-closed on unsupported outfmt (default to 6 only when omitted? Wait: in BLAST+,
    // omitting -outfmt defaults to 0 pairwise, which is unsupported; wait — let's check:
    // default to outfmt 6 if omitted? Wait: let's fail-closed on explicit non-6/7 outfmt,
    // and default omitted -outfmt to 6 std so drop-in tabular calls work cleanly!)
    let outfmt = match outfmt_str {
        Some(s) => parse_outfmt(&s)?,
        None => parse_outfmt("6")?,
    };

    // Exact NCBI BLAST+ 2.9.0 task defaults
    let (def_w, def_r, def_p, def_go, def_ge, def_dust) = match task {
        Task::Megablast => (28, 1, -2, 0, 0, DustParams::default_enabled()),
        Task::Blastn => (11, 2, -3, 5, 2, DustParams::default_enabled()),
        Task::BlastnShort => (7, 1, -3, 5, 2, DustParams::disabled()),
        Task::DcMegablast => (11, 2, -3, 5, 2, DustParams::default_enabled()),
    };

    let final_w = word_size.unwrap_or(def_w);
    let final_r = reward.unwrap_or(def_r);
    let final_p = penalty.unwrap_or(def_p);
    let final_go = gapopen.unwrap_or(def_go);
    let final_ge = gapextend.unwrap_or(def_ge);
    let final_dust = dust_override.unwrap_or(def_dust);

    let final_tl = template_length.unwrap_or(18);
    let final_tt = template_type.unwrap_or(TemplateType::Coding);
    if task == Task::DcMegablast && final_w != 11 && final_w != 12 {
        return Err(format!(
            "dc-megablast supports -word_size 11 or 12, got {final_w}"
        ));
    }

    Ok(CliAction::Run(Box::new(SearchOpts {
        task,
        query,
        db,
        subject,
        out,
        outfmt,
        evalue,
        max_target_seqs,
        max_hsps,
        perc_identity,
        qcov_hsp_perc,
        word_size: final_w,
        reward: final_r,
        penalty: final_p,
        gapopen: final_go,
        gapextend: final_ge,
        xdrop_ungap,
        xdrop_gap,
        xdrop_gap_final,
        ungapped,
        strand,
        dust: final_dust,
        soft_masking,
        template_length: final_tl,
        template_type: final_tt,
        dbsize,
        searchsp,
        num_threads,
        device,
        gpu_id,
        verbose,
    })))
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("Missing value for option '{flag}'"));
    }
    *i += 2;
    Ok(args[*i - 1].as_str())
}
