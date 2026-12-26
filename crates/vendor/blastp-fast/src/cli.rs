//! Command-line front end: NCBI-style single-dash options identical to `blastp` 2.9.0, plus
//! `--device auto|cuda|cpu` and `--info`.

use crate::types::SearchOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Args {
    pub query: Option<String>,
    pub db: Option<String>,
    pub subject: Option<String>,
    pub out: Option<String>,
    pub outfmt: String,
    pub num_threads: usize,
    pub num_descriptions: Option<usize>,
    pub num_alignments: Option<usize>,
    pub max_target_seqs: Option<usize>,
    pub line_length: usize,
    pub parse_deflines: bool,
    pub show_gis: bool,
    pub device: Device,
    pub gpu_id: i32,
    pub info: bool,
    pub opts: SearchOptions,
}

const USAGE: &str = "USAGE
  blastp [-h] [-help] [-version] [-query input_file] [-db database_name]
    [-subject subject_input_file] [-out output_file] [-evalue evalue]
    [-word_size int_value] [-gapopen open_penalty] [-gapextend extend_penalty]
    [-matrix matrix_name] [-threshold float_value] [-comp_based_stats compo]
    [-outfmt format] [-num_descriptions int_value] [-num_alignments int_value]
    [-line_length line_length] [-seg SEG_options] [-max_hsps int_value]
    [-max_target_seqs num_sequences] [-dbsize num_letters] [-searchsp int_value]
    [-xdrop_ungap float_value] [-xdrop_gap float_value] [-xdrop_gap_final float_value]
    [-window_size int_value] [-ungapped] [-parse_deflines] [-num_threads int_value]
    [-use_sw_tback] [-task blastp] [--device auto|cuda|cpu] [--gpu N] [--info]

DESCRIPTION
   Protein-Protein BLAST 2.9.0+ compatible search (blastp-fast native engine)
";

fn need<'a>(it: &mut std::slice::Iter<'a, String>, flag: &str) -> Result<&'a str, String> {
    it.next().map(|s| s.as_str()).ok_or_else(|| format!("Argument \"{}\". Value is missing", flag.trim_start_matches('-')))
}

fn num<T: std::str::FromStr>(v: &str, flag: &str) -> Result<T, String> {
    v.trim().parse::<T>().map_err(|_| format!("Argument \"{}\". Illegal value: `{}'", flag.trim_start_matches('-'), v))
}

/// (gap open, gap extend, word threshold, two-hit window) defaults per matrix.
fn matrix_defaults(matrix: &str) -> (i32, i32, i32, i32) {
    match matrix.to_ascii_uppercase().as_str() {
        "BLOSUM45" => (14, 2, 14, 60),
        "BLOSUM50" => (13, 2, 11, 40),
        "BLOSUM80" => (10, 1, 12, 25),
        "BLOSUM90" => (10, 1, 11, 40),
        "PAM30" => (9, 1, 16, 15),
        "PAM70" => (10, 1, 14, 20),
        "PAM250" => (14, 2, 11, 40),
        "IDENTITY" => (15, 2, 27, 40),
        _ => (11, 1, 11, 40),
    }
}

pub enum Parsed {
    Run(Box<Args>),
    Exit(i32),
}

pub fn parse(argv: &[String]) -> Result<Parsed, String> {
    let mut a = Args {
        query: None,
        db: None,
        subject: None,
        out: None,
        outfmt: "0".into(),
        num_threads: 1,
        num_descriptions: None,
        num_alignments: None,
        max_target_seqs: None,
        line_length: 60,
        parse_deflines: false,
        show_gis: false,
        device: Device::Auto,
        gpu_id: 0,
        info: false,
        opts: SearchOptions::default(),
    };
    let mut cbs_set = false;
    let (mut go_set, mut ge_set, mut thr_set, mut win_set) = (false, false, false, false);
    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        let f = arg.as_str();
        let (flag, inline) = match f.split_once('=') {
            Some((k, v)) if f.starts_with("--") => (k, Some(v.to_string())),
            _ => (f, None),
        };
        let val = |it: &mut std::slice::Iter<String>| -> Result<String, String> {
            match &inline {
                Some(v) => Ok(v.clone()),
                None => need(it, flag).map(|s| s.to_string()),
            }
        };
        match flag {
            "-h" | "-help" | "--help" => {
                print!("{USAGE}");
                return Ok(Parsed::Exit(0));
            }
            "-version" | "--version" => {
                println!("blastp: 2.9.0+\n Package: blast 2.9.0, build blastp-fast {}", env!("CARGO_PKG_VERSION"));
                return Ok(Parsed::Exit(0));
            }
            "-query" => a.query = Some(val(&mut it)?),
            "-db" => a.db = Some(val(&mut it)?),
            "-subject" => a.subject = Some(val(&mut it)?),
            "-out" => a.out = Some(val(&mut it)?),
            "-outfmt" => a.outfmt = val(&mut it)?,
            "-evalue" => a.opts.evalue = num(&val(&mut it)?, flag)?,
            "-word_size" => {
                let w: usize = num(&val(&mut it)?, flag)?;
                if w != 3 && w != 2 {
                    return Err(format!("Argument \"word_size\". Unsupported by blastp-fast: {w} (2 or 3)"));
                }
                a.opts.word_size = w;
            }
            "-gapopen" => {
                a.opts.gap_open = num(&val(&mut it)?, flag)?;
                go_set = true;
            }
            "-gapextend" => {
                a.opts.gap_extend = num(&val(&mut it)?, flag)?;
                ge_set = true;
            }
            "-matrix" => a.opts.matrix = val(&mut it)?.to_ascii_uppercase(),
            "-threshold" => {
                let t: f64 = num(&val(&mut it)?, flag)?;
                a.opts.threshold = t as i32;
                thr_set = true;
            }
            "-comp_based_stats" => {
                let v = val(&mut it)?;
                a.opts.comp_based_stats = match v.as_str() {
                    "0" | "F" | "f" => 0,
                    "1" => 1,
                    "2" | "D" | "d" | "T" | "t" => 2,
                    "3" => 3,
                    _ => return Err(format!("Argument \"comp_based_stats\". Illegal value: `{v}'")),
                };
                cbs_set = true;
            }
            "-num_descriptions" => a.num_descriptions = Some(num(&val(&mut it)?, flag)?),
            "-num_alignments" => a.num_alignments = Some(num(&val(&mut it)?, flag)?),
            "-line_length" => a.line_length = num(&val(&mut it)?, flag)?,
            "-seg" => {
                let v = val(&mut it)?;
                if v != "no" {
                    return Err("Argument \"seg\". blastp-fast supports only `-seg no' (the blastp default)".into());
                }
            }
            "-max_hsps" => a.opts.max_hsps = Some(num(&val(&mut it)?, flag)?),
            "-max_target_seqs" => a.max_target_seqs = Some(num(&val(&mut it)?, flag)?),
            "-culling_limit" => a.opts.culling_limit = Some(num(&val(&mut it)?, flag)?),
            "-dbsize" => a.opts.dbsize = Some(num(&val(&mut it)?, flag)?),
            "-searchsp" => a.opts.searchsp = Some(num(&val(&mut it)?, flag)?),
            "-xdrop_ungap" => a.opts.xdrop_ungap = num(&val(&mut it)?, flag)?,
            "-xdrop_gap" => a.opts.xdrop_gap = num(&val(&mut it)?, flag)?,
            "-xdrop_gap_final" => a.opts.xdrop_gap_final = num(&val(&mut it)?, flag)?,
            "-window_size" => {
                a.opts.window_size = num(&val(&mut it)?, flag)?;
                win_set = true;
            }
            "-ungapped" => a.opts.ungapped = true,
            "-use_sw_tback" => a.opts.use_sw_tback = true,
            "-parse_deflines" => a.parse_deflines = true,
            "-show_gis" => a.show_gis = true,
            "-num_threads" => a.num_threads = num::<usize>(&val(&mut it)?, flag)?.max(1),
            "-task" => {
                let v = val(&mut it)?;
                if v != "blastp" {
                    return Err(format!("Argument \"task\". blastp-fast implements task `blastp' only (got `{v}')"));
                }
            }
            "--device" | "-device" => {
                a.device = match val(&mut it)?.as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    v => return Err(format!("--device: expected auto|cuda|cpu, got `{v}'")),
                }
            }
            "--gpu" => a.gpu_id = num(&val(&mut it)?, flag)?,
            "--info" | "-info" => a.info = true,
            _ => return Err(format!("Unknown argument: \"{}\"", f.trim_start_matches('-'))),
        }
    }
    // BLAST_GetProteinGapExistenceExtendParams / BLAST_GetSuggestedThreshold /
    // BLAST_GetSuggestedWindowSize: matrix-specific defaults for options left unset.
    let (go, ge, thr, win) = matrix_defaults(&a.opts.matrix);
    if !go_set {
        a.opts.gap_open = go;
    }
    if !ge_set {
        a.opts.gap_extend = ge;
    }
    if !thr_set {
        a.opts.threshold = thr;
    }
    if !win_set {
        a.opts.window_size = win;
    }
    if a.opts.ungapped && !cbs_set {
        a.opts.comp_based_stats = 0;
    }
    if a.info {
        return Ok(Parsed::Run(Box::new(a)));
    }
    if a.db.is_some() && a.subject.is_some() {
        return Err("Argument \"db\". Incompatible with argument:  `subject'".into());
    }
    if a.db.is_none() && a.subject.is_none() {
        return Err("Either a BLAST database or subject sequence(s) must be specified".into());
    }
    Ok(Parsed::Run(Box::new(a)))
}

pub fn main_entry() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse(&argv) {
        Ok(Parsed::Exit(c)) => c,
        Ok(Parsed::Run(a)) => match crate::engine::run(&a) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("BLAST engine error: {e}");
                3
            }
        },
        Err(e) => {
            eprintln!("{USAGE}\nBLAST query/options error: {e}\nPlease refer to the BLAST+ user manual.");
            1
        }
    }
}
