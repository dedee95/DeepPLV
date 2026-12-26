//! Core library for DeepPLV: biological algorithms, scanning, annotation, and lineage classification.

pub mod bio_blastn;
pub mod bio_blastp;
pub mod bio_hmmer;
pub mod bio_prodigal;
pub mod classify;
pub mod fasta;
pub mod gff;
pub mod logging;
pub mod scan;

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

pub const VERSION: &str = "1.1.0";
pub const MCP_LABEL: &str = "MCP";
pub const PLV_HALLMARK_ORDER: &[&str] = &[
    "MCP",
    "mCP",
    "ATPase",
    "endonuc",
    "MTase",
    "pPolB",
    "RVE",
    "Tet",
    "Tlr6FP",
    "YR",
    "Lipase",
    "Laminin_G_3",
    "Peptidase_S74",
    "SF3_Helicase",
    "VLTF3",
];

#[inline]
pub fn is_core_capsid(name: &str) -> bool {
    name == "MCP" || name == "mCP"
}

pub fn format_plv_id(prefix: &str, index: usize, candidate: bool) -> String {
    let base = if prefix.to_ascii_lowercase().ends_with("plv") {
        prefix.to_string()
    } else {
        format!("{prefix}PLV")
    };
    if candidate {
        format!("{base}cand_{index:03}")
    } else {
        format!("{base}_{index:03}")
    }
}

pub fn validate_prefix(prefix: &str) -> Result<String, String> {
    if prefix.is_empty()
        || prefix
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '\t' | '\n' | ' '))
    {
        return Err(
            "Invalid prefix; use a single identifier without whitespace or slashes".into(),
        );
    }
    Ok(prefix.to_string())
}

#[derive(Debug, Clone)]
pub struct Defaults {
    pub window: usize,
    pub step: usize,
    pub refine_window: usize,
    pub refine_step: usize,
    pub refine_flank: usize,
    pub batch_size: usize,
    pub rc_average: bool,
    pub min_score: f64,
    pub extend_score: f64,
    pub annotation: bool,
    pub tir_tsd: bool,
    pub max_n_fraction: f64,
    pub min_plv_length: usize,
    pub max_plv_length: usize,
    pub coarse_merge_gap: usize,
    pub refined_merge_gap: usize,
    pub adaptive_step: usize,
    pub adaptive_flank: usize,
    pub adaptive_edge: bool,
    pub valley_score: f64,
    pub valley_min_windows: usize,
    pub max_tir_flank: usize,
    pub min_tir_coverage: f64,
    pub tir_max_hallmark_extension: usize,
    pub tir_min_insert: usize,
    pub tir_max_insert: usize,
    pub tir_min_len: usize,
    pub tir_max_len: usize,
    pub tir_min_id: f64,
    pub tir_min_entropy: f64,
    pub tir_max_kmer_frac: f64,
    pub tir_max_tandem_frac: f64,
    pub tir_max_tandem_period: usize,
    pub tsd_min: usize,
    pub tsd_max: usize,
    pub tsd_max_slide: usize,
    pub hmm_evalue: f64,
    pub pgap_enabled: bool,
    pub pgap_unannotated_only: bool,
    pub host_gene_max_overlap_bp: usize,
    pub max_coarse_island: usize,
    pub orf_flank: usize,
    pub orf_max_extension: usize,
    pub candidate_tir_only_min_id: f64,
    pub candidate_tir_only_min_len: usize,
    pub candidate_tir_only_min_geometry: f64,
    pub candidate_tir_only_min_model: f64,
    pub candidate_tir_only_min_distinct_windows: usize,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            window: 8192,
            step: 4096,
            refine_window: 4096,
            refine_step: 1024,
            refine_flank: 12288,
            batch_size: 16,
            rc_average: true,
            min_score: 0.90,
            extend_score: 0.50,
            annotation: true,
            tir_tsd: true,
            max_n_fraction: 0.05,
            min_plv_length: 3000,
            max_plv_length: 50000,
            coarse_merge_gap: 0,
            refined_merge_gap: 0,
            adaptive_step: 128,
            adaptive_flank: 2048,
            adaptive_edge: true,
            valley_score: 0.30,
            valley_min_windows: 3,
            max_tir_flank: 25000,
            min_tir_coverage: 0.60,
            tir_max_hallmark_extension: 10000,
            // Updated from 6000 -> 4000 to facilitate small PLV TIR searching
            tir_min_insert: 4000,
            tir_max_insert: 50000,
            tir_min_len: 100,
            tir_max_len: 2000,
            tir_min_id: 65.0,
            tir_min_entropy: 2.0,
            tir_max_kmer_frac: 0.70,
            tir_max_tandem_frac: 0.70,
            tir_max_tandem_period: 12,
            tsd_min: 4,
            tsd_max: 20,
            tsd_max_slide: 2,
            hmm_evalue: 1e-5,
            pgap_enabled: true,
            pgap_unannotated_only: true,
            host_gene_max_overlap_bp: 0,
            max_coarse_island: 100000,
            orf_flank: 10000,
            orf_max_extension: 10000,
            candidate_tir_only_min_id: 85.0,
            candidate_tir_only_min_len: 150,
            candidate_tir_only_min_geometry: 0.30,
            candidate_tir_only_min_model: 0.95,
            candidate_tir_only_min_distinct_windows: 2,
        }
    }
}

/// Natural sort key comparison matching Python `_natural_key`.
pub fn cmp_natural(a: &str, b: &str) -> Ordering {
    let mut ia = a.as_bytes();
    let mut ib = b.as_bytes();
    while !ia.is_empty() && !ib.is_empty() {
        let da = ia[0].is_ascii_digit();
        let db = ib[0].is_ascii_digit();
        match (da, db) {
            (true, true) => {
                let la = ia.iter().take_while(|c| c.is_ascii_digit()).count();
                let lb = ib.iter().take_while(|c| c.is_ascii_digit()).count();
                let na: u128 = std::str::from_utf8(&ia[..la])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let nb: u128 = std::str::from_utf8(&ib[..lb])
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                match na.cmp(&nb) {
                    Ordering::Equal => {
                        ia = &ia[la..];
                        ib = &ib[lb..];
                    }
                    ord => return ord,
                }
            }
            (false, false) => {
                let la = ia.iter().take_while(|c| !c.is_ascii_digit()).count();
                let lb = ib.iter().take_while(|c| !c.is_ascii_digit()).count();
                let sa = std::str::from_utf8(&ia[..la])
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let sb = std::str::from_utf8(&ib[..lb])
                    .unwrap_or("")
                    .to_ascii_lowercase();
                match sa.cmp(&sb) {
                    Ordering::Equal => {
                        ia = &ia[la..];
                        ib = &ib[lb..];
                    }
                    ord => return ord,
                }
            }
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
        }
    }
    ia.len().cmp(&ib.len())
}

pub fn cmp_hallmark(a: &str, b: &str) -> Ordering {
    let pa = PLV_HALLMARK_ORDER.iter().position(|&x| x == a);
    let pb = PLV_HALLMARK_ORDER.iter().position(|&x| x == b);
    match (pa, pb) {
        (Some(i), Some(j)) => i.cmp(&j),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => cmp_natural(a, b),
    }
}

pub fn gc_of_seq(seq: &[u8]) -> f64 {
    if seq.is_empty() {
        return f64::NAN;
    }
    let mut gc = 0usize;
    let mut at = 0usize;
    for &b in seq {
        match b.to_ascii_uppercase() {
            b'G' | b'C' => gc += 1,
            b'A' | b'T' => at += 1,
            _ => {}
        }
    }
    if gc + at == 0 {
        f64::NAN
    } else {
        100.0 * (gc as f64) / ((gc + at) as f64)
    }
}

pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b {
            b'A' => b'T',
            b'a' => b't',
            b'C' => b'G',
            b'c' => b'g',
            b'G' => b'C',
            b'g' => b'c',
            b'T' => b'A',
            b't' => b'a',
            other => other,
        });
    }
    out
}

/// Platform user data directory for DeepPLV (replaces `platformdirs`).
pub fn platform_database_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME")
            .map_err(|_| "Cannot resolve HOME directory for database path".to_string())?;
        Ok(PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("DeepPLV")
            .join("database"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let base = if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                PathBuf::from(xdg)
            } else {
                let home = std::env::var("HOME")
                    .map_err(|_| "Cannot resolve HOME directory for database path".to_string())?;
                PathBuf::from(home).join(".local").join("share")
            }
        } else {
            let home = std::env::var("HOME")
                .map_err(|_| "Cannot resolve HOME directory for database path".to_string())?;
            PathBuf::from(home).join(".local").join("share")
        };
        Ok(base.join("DeepPLV").join("database"))
    }
}

/// Ordered candidate directories searched when `-db` is omitted or during `DeepPLV download`.
fn candidate_database_dirs() -> Result<Vec<PathBuf>, String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.iter().any(|d| d == &p) {
            dirs.push(p);
        }
    };

    if let Ok(exe) = std::env::current_exe() {
        let exe_resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(exe_dir) = exe_resolved.parent() {
            push_unique(exe_dir.join("database"));
            if let Some(p1) = exe_dir.parent() {
                push_unique(p1.join("database"));
                if let Some(p2) = p1.parent() {
                    push_unique(p2.join("database"));
                }
            }
        }
    }
    if let Some(repo_db) = option_env!("DEEPPLV_REPO_DB") {
        let trimmed = repo_db.trim();
        if !trimmed.is_empty() {
            push_unique(expand_tilde(Path::new(trimmed)));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        push_unique(cwd.join("database"));
    }
    push_unique(platform_database_dir()?);
    Ok(dirs)
}

/// Platform-native default database directory (used by `DeepPLV download`).
pub fn default_database_dir() -> Result<PathBuf, String> {
    if let Ok(override_dir) = std::env::var("DEEPPLV_DB") {
        if !override_dir.trim().is_empty() {
            return Ok(expand_tilde(Path::new(override_dir.trim())));
        }
    }
    let candidates = candidate_database_dirs()?;
    for cand in &candidates {
        if cand.is_dir() {
            return Ok(std::fs::canonicalize(cand).unwrap_or_else(|_| cand.clone()));
        }
    }
    platform_database_dir()
}

/// Resolve the DeepPLV database directory: uses explicit `-db` when provided, otherwise
/// auto-detects from `$DEEPPLV_DB`, the repository `database/` directory, `./database`,
/// or the OS user data directory.
pub fn resolve_database_dir(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(dir) = explicit {
        return Ok(dir);
    }
    if let Ok(override_dir) = std::env::var("DEEPPLV_DB") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            let p = expand_tilde(Path::new(trimmed));
            validate_core_database(&p).map_err(|e| {
                format!("DEEPPLV_DB ({}) is not a valid DeepPLV database: {e}", p.display())
            })?;
            return Ok(std::fs::canonicalize(&p).unwrap_or(p));
        }
    }
    let candidates = candidate_database_dirs()?;
    for cand in &candidates {
        if cand.is_dir() && validate_core_database(cand).is_ok() {
            return Ok(std::fs::canonicalize(cand).unwrap_or_else(|_| cand.clone()));
        }
    }
    let searched = candidates
        .iter()
        .map(|p| format!("  - {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "Could not automatically locate a valid DeepPLV database directory.\n\
         Searched:\n{searched}\n\
         Specify -db <database> or run `DeepPLV download` to install the core database."
    ))
}

pub fn expand_tilde(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

pub fn find_backbone_weights(db: &Path) -> Result<PathBuf, String> {
    let preferred = db.join("deepplv.safetensors");
    if preferred.is_file() {
        return Ok(preferred);
    }
    let mut matches: Vec<PathBuf> = std::fs::read_dir(db)
        .map_err(|e| format!("Cannot read database directory {}: {e}", db.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .contains("embedding_mean_max")
        })
        .collect();
    matches.sort();
    if matches.len() == 1 {
        return Ok(matches.remove(0));
    }
    if db.join("deepplv.pt").is_file() {
        return Err(format!(
            "Found legacy PyTorch checkpoint deepplv.pt in {}, but native DeepPLV requires deepplv.safetensors. \
             Convert once using: python scripts/export_models.py -db {}",
            db.display(),
            db.display()
        ));
    }
    Err(format!(
        "Missing DeepPLV backbone model deepplv.safetensors in {}",
        db.display()
    ))
}

pub fn find_svm_weights(db: &Path) -> Result<PathBuf, String> {
    let preferred = db.join("svm_embedding_mean_max.safetensors");
    if preferred.is_file() {
        return Ok(preferred);
    }
    let mut matches: Vec<PathBuf> = std::fs::read_dir(db)
        .map_err(|e| format!("Cannot read database directory {}: {e}", db.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.contains("embedding_mean_max") && n.ends_with(".safetensors"))
                    .unwrap_or(false)
        })
        .collect();
    matches.sort();
    if matches.len() == 1 {
        return Ok(matches.remove(0));
    }
    if db.join("svm_embedding_mean_max.joblib").is_file() {
        return Err(format!(
            "Found legacy svm_embedding_mean_max.joblib in {}, but native DeepPLV requires svm_embedding_mean_max.safetensors. \
             Convert once using: python scripts/export_models.py -db {}",
            db.display(),
            db.display()
        ));
    }
    Err(format!(
        "Missing SVM classifier svm_embedding_mean_max.safetensors in {}",
        db.display()
    ))
}

pub fn validate_hmm_header(path: &Path) -> Result<(), String> {
    use std::io::{BufRead, BufReader};
    let f = std::fs::File::open(path)
        .map_err(|e| format!("Cannot open HMM database {}: {e}", path.display()))?;
    let mut line = String::new();
    let mut rdr = BufReader::new(f);
    rdr.read_line(&mut line)
        .map_err(|e| format!("Cannot read HMM database {}: {e}", path.display()))?;
    if !line.starts_with("HMMER3/") {
        return Err(format!("Invalid HMM database: {}", path.display()));
    }
    Ok(())
}

pub fn validate_core_database(db: &Path) -> Result<(), String> {
    if !db.is_dir() {
        return Err(format!("Database directory not found: {}", db.display()));
    }
    find_backbone_weights(db)?;
    find_svm_weights(db)?;
    for name in ["PLV_hallmarks.hmm", "MCP_nonPLV.hmm"] {
        let p = db.join(name);
        if !p.is_file() {
            return Err(format!("Missing required database file: {}", p.display()));
        }
        validate_hmm_header(&p)?;
    }
    Ok(())
}
