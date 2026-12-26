//! Pure-Rust database downloader (`DeepPLV download`) with zero external shell dependencies.
//!
//! Fixes the GitHub 404 issue by downloading from `main/database` (overridable via
//! `DEEPPLV_ASSET_BASE_URL`), validates Safetensors and HMMER3 headers, and installs
//! optional Pfam-A and NCBI PGAP profiles atomically.

use deepplv_core::logging::Logger;
use deepplv_core::{default_database_dir, validate_hmm_header, VERSION};
use flate2::read::MultiGzDecoder;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use tar::Archive;

const DEFAULT_ASSET_BASE_URL: &str =
    "https://raw.githubusercontent.com/dedee95/DeepPLV/main/database";
const PFAM_URL: &str = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz";
const PGAP_URL: &str = "https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.HMM.tgz";
const PGAP_TSV_URL: &str = "https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.tsv";

fn build_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .user_agent(&format!("DeepPLV/{VERSION}"))
        .timeout_connect(std::time::Duration::from_secs(30))
        .timeout_read(std::time::Duration::from_secs(300))
        .build()
}

fn download_via_ureq(url: &str, dest: &Path, label: &str, log: &Logger) -> Result<(), String> {
    let agent = build_http_agent();
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("Unable to download {label} from {url}: {e}"))?;
    let expected_len: Option<u64> = resp
        .header("Content-Length")
        .and_then(|s| s.trim().parse::<u64>().ok());
    let mut reader = resp.into_reader();
    let f = File::create(dest).map_err(|e| format!("Cannot create {}: {e}", dest.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    let mut last_report = std::time::Instant::now();
    let is_tty = std::io::IsTerminal::is_terminal(&io::stderr());

    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                w.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                total += n as u64;
                if is_tty && last_report.elapsed().as_millis() >= 250 {
                    if let Some(exp) = expected_len {
                        let pct = (total as f64 / exp.max(1) as f64) * 100.0;
                        let _ = write!(
                            io::stderr(),
                            "\r  {label}: {:.1} / {:.1} MB ({pct:.1}%)   ",
                            total as f64 / 1e6,
                            exp as f64 / 1e6
                        );
                    } else {
                        let _ = write!(
                            io::stderr(),
                            "\r  {label}: {:.1} MB   ",
                            total as f64 / 1e6
                        );
                    }
                    let _ = io::stderr().flush();
                    last_report = std::time::Instant::now();
                }
            }
            Err(e) => {
                if is_tty && total > 0 {
                    let _ = writeln!(io::stderr());
                }
                return Err(format!("Read error downloading {label}: {e}"));
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    if is_tty && total > 0 {
        let _ = writeln!(io::stderr());
    }
    if total == 0 {
        return Err(format!("Empty response downloading {label} from {url}"));
    }
    log.info(&format!(
        "Download complete | {label} ({:.2} MB)",
        total as f64 / 1e6
    ));
    Ok(())
}

/// Optional fallback using system `curl` or `wget` when pure-Rust TLS/proxy hits a
/// network/middlebox/TUN reset (e.g. macOS system proxy or institutional TLS gateway).
fn download_via_system_tool(
    url: &str,
    dest: &Path,
    label: &str,
    log: &Logger,
) -> Result<(), String> {
    let dest_str = dest
        .to_str()
        .ok_or_else(|| "Non-UTF8 destination path".to_string())?;
    if let Ok(status) = Command::new("curl")
        .args([
            "-fSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
            "-o",
            dest_str,
            url,
        ])
        .status()
    {
        if status.success() {
            let size = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
            if size > 0 {
                log.info(&format!(
                    "Download complete (curl fallback) | {label} ({:.2} MB)",
                    size as f64 / 1e6
                ));
                return Ok(());
            }
        }
        let _ = fs::remove_file(dest);
    }
    if let Ok(status) = Command::new("wget")
        .args(["-O", dest_str, "--tries=3", "--timeout=30", url])
        .status()
    {
        if status.success() {
            let size = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
            if size > 0 {
                log.info(&format!(
                    "Download complete (wget fallback) | {label} ({:.2} MB)",
                    size as f64 / 1e6
                ));
                return Ok(());
            }
        }
        let _ = fs::remove_file(dest);
    }
    Err(format!("Fallback download failed for {label} from {url}"))
}

fn download_url(url: &str, dest: &Path, label: &str, log: &Logger) -> Result<(), String> {
    log.info(&format!("Downloading {label}"));
    let mut last_err = String::new();
    for attempt in 1..=2 {
        match download_via_ureq(url, dest, label, log) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last_err = e;
                let _ = fs::remove_file(dest);
                if attempt < 2 {
                    log.warning(&format!("Retry {attempt}/2 failed for {label}: {last_err}"));
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            }
        }
    }
    log.warning(&format!(
        "Native HTTPS download failed for {label} ({last_err}); trying system curl/wget fallback"
    ));
    if download_via_system_tool(url, dest, label, log).is_ok() {
        return Ok(());
    }
    Err(last_err)
}

fn valid_safetensors(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() < 16 {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut len_bytes = [0u8; 8];
    if f.read_exact(&mut len_bytes).is_err() {
        return false;
    }
    let hdr_len = u64::from_le_bytes(len_bytes);
    hdr_len >= 2 && 8 + hdr_len <= meta.len()
}

fn valid_pgap_metadata(path: &Path) -> bool {
    let Ok(f) = File::open(path) else {
        return false;
    };
    let mut rdr = BufReader::new(f);
    let mut header = String::new();
    if rdr.read_line(&mut header).unwrap_or(0) == 0 {
        return false;
    }
    let cleaned = header
        .trim_start_matches('\u{feff}')
        .trim_start_matches('#')
        .trim_end_matches(&['\r', '\n'][..]);
    let cols: Vec<String> = cleaned
        .split('\t')
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let has_acc = cols.iter().any(|c| c == "ncbi_accession");
    let has_lbl = cols.iter().any(|c| c == "label");
    let mut second = String::new();
    let has_data = rdr.read_line(&mut second).unwrap_or(0) > 0;
    has_acc && has_lbl && has_data
}

fn count_valid_pgap_hmms(dir: &Path) -> Result<usize, String> {
    if !dir.is_dir() {
        return Ok(0);
    }
    let mut count = 0usize;
    fn walk(d: &Path, count: &mut usize) -> Result<(), String> {
        for entry in fs::read_dir(d).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_dir() {
                walk(&p, count)?;
            } else if p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("hmm"))
                .unwrap_or(false)
            {
                validate_hmm_header(&p)?;
                *count += 1;
            }
        }
        Ok(())
    }
    walk(dir, &mut count)?;
    Ok(count)
}

fn replace_file(staged: &Path, dest: &Path) -> Result<(), String> {
    fs::rename(staged, dest)
        .map_err(|e| format!("Unable to install {}: {e}", dest.display()))
}

fn install_core_file(
    db_dir: &Path,
    work_dir: &Path,
    base_url: &str,
    filename: &str,
    is_hmm: bool,
    log: &Logger,
) -> Result<(), String> {
    let dest = db_dir.join(filename);
    let already_ok = if is_hmm {
        dest.is_file() && validate_hmm_header(&dest).is_ok()
    } else {
        valid_safetensors(&dest)
    };
    if already_ok {
        log.info(&format!("Core database already installed | {filename}"));
        return Ok(());
    }
    if dest.exists() {
        log.warning(&format!(
            "Existing core file failed validation; downloading a replacement | {filename}"
        ));
    }
    let staged = work_dir.join(filename);
    let url = format!("{}/{filename}", base_url.trim_end_matches('/'));
    download_url(&url, &staged, filename, log)?;
    if is_hmm {
        validate_hmm_header(&staged)?;
    } else if !valid_safetensors(&staged) {
        return Err(format!("Downloaded model failed validation: {filename}"));
    }
    replace_file(&staged, &dest)?;
    log.info(&format!("Core database installed | {}", dest.display()));
    Ok(())
}

fn install_pfam(db_dir: &Path, work_dir: &Path, log: &Logger) -> Result<(), String> {
    let dest = db_dir.join("Pfam-A.hmm");
    if dest.is_file() && validate_hmm_header(&dest).is_ok() {
        log.info("Pfam database already installed | Pfam-A.hmm");
        return Ok(());
    }
    let compressed = work_dir.join("Pfam-A.hmm.gz");
    let staged = work_dir.join("Pfam-A.hmm");
    download_url(PFAM_URL, &compressed, "Pfam-A.hmm.gz", log)?;

    let f_in = File::open(&compressed).map_err(|e| e.to_string())?;
    let mut dec = MultiGzDecoder::new(BufReader::with_capacity(1 << 20, f_in));
    let f_out = File::create(&staged).map_err(|e| e.to_string())?;
    let mut w = BufWriter::with_capacity(1 << 20, f_out);
    io::copy(&mut dec, &mut w).map_err(|e| format!("Pfam decompression failed: {e}"))?;
    w.flush().map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&compressed);

    validate_hmm_header(&staged)?;
    replace_file(&staged, &dest)?;
    log.info(&format!("Pfam database installed | {}", dest.display()));
    Ok(())
}

fn install_pgap(db_dir: &Path, work_dir: &Path, log: &Logger) -> Result<(), String> {
    let dest_dir = db_dir.join("hmm_PGAP");
    let dest_tsv = db_dir.join("hmm_PGAP.tsv");
    if dest_dir.is_dir() && valid_pgap_metadata(&dest_tsv) {
        if let Ok(cnt) = count_valid_pgap_hmms(&dest_dir) {
            if cnt > 0 {
                log.info(&format!("PGAP database already installed | profiles={cnt}"));
                return Ok(());
            }
        }
    }

    let archive_path = work_dir.join("hmm_PGAP.HMM.tgz");
    let tsv_staged = work_dir.join("hmm_PGAP.tsv");
    download_url(PGAP_URL, &archive_path, "hmm_PGAP.HMM.tgz", log)?;
    download_url(PGAP_TSV_URL, &tsv_staged, "hmm_PGAP.tsv", log)?;
    if !valid_pgap_metadata(&tsv_staged) {
        return Err(
            "PGAP metadata is invalid; expected ncbi_accession and label columns".into(),
        );
    }

    let staged_dir = work_dir.join("hmm_PGAP");
    fs::create_dir_all(&staged_dir).map_err(|e| e.to_string())?;

    let f_arc = File::open(&archive_path).map_err(|e| e.to_string())?;
    let dec = MultiGzDecoder::new(BufReader::with_capacity(1 << 20, f_arc));
    let mut archive = Archive::new(dec);
    let mut count = 0usize;

    for entry_res in archive
        .entries()
        .map_err(|e| format!("PGAP archive read error: {e}"))?
    {
        let mut entry = entry_res.map_err(|e| format!("PGAP archive entry error: {e}"))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let rel = entry
            .path()
            .map_err(|e| e.to_string())?
            .into_owned();
        for comp in rel.components() {
            if matches!(comp, Component::RootDir | Component::ParentDir | Component::Prefix(_)) {
                return Err(format!("Unsafe path found in PGAP archive: {}", rel.display()));
            }
        }
        let lower = rel.to_string_lossy().to_ascii_lowercase();
        let is_gz = lower.ends_with(".hmm.gz");
        let is_hmm = lower.ends_with(".hmm");
        if !is_hmm && !is_gz {
            continue;
        }
        // Strip leading `hmm_PGAP.HMM/` or `hmm_PGAP/` prefix if present
        let mut clean_rel: PathBuf = rel.clone();
        if let Ok(stripped) = rel.strip_prefix("hmm_PGAP.HMM") {
            clean_rel = stripped.to_path_buf();
        } else if let Ok(stripped) = rel.strip_prefix("hmm_PGAP") {
            clean_rel = stripped.to_path_buf();
        }
        if is_gz {
            clean_rel.set_extension("");
        }
        let target = staged_dir.join(&clean_rel);
        if let Some(p) = target.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let f_out = File::create(&target).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f_out);
        if is_gz {
            let mut gz = MultiGzDecoder::new(entry);
            io::copy(&mut gz, &mut w).map_err(|e| e.to_string())?;
        } else {
            io::copy(&mut entry, &mut w).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        validate_hmm_header(&target)?;
        count += 1;
    }
    let _ = fs::remove_file(&archive_path);
    if count == 0 {
        return Err("No .hmm or .hmm.gz profiles were found in the PGAP archive".into());
    }
    log.info(&format!("PGAP HMM profiles validated | profiles={count}"));

    if dest_dir.exists() {
        fs::remove_dir_all(&dest_dir).map_err(|e| e.to_string())?;
    }
    fs::rename(&staged_dir, &dest_dir).map_err(|e| e.to_string())?;
    replace_file(&tsv_staged, &dest_tsv)?;
    log.info(&format!("PGAP database installed | {}", dest_dir.display()));
    log.info(&format!("PGAP metadata installed | {}", dest_tsv.display()));
    Ok(())
}

pub fn run_download() -> Result<(), String> {
    let log = Logger::stderr_only();
    let db_dir = default_database_dir()?;
    fs::create_dir_all(&db_dir)
        .map_err(|e| format!("Cannot create database directory {}: {e}", db_dir.display()))?;
    let base_url = std::env::var("DEEPPLV_ASSET_BASE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_ASSET_BASE_URL.to_string());

    let pid = std::process::id();
    let work_dir = db_dir.join(format!(".deepplv_download.{pid}"));
    if work_dir.exists() {
        let _ = fs::remove_dir_all(&work_dir);
    }
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let result = (|| -> Result<(), String> {
        log.info(&format!("DeepPLV database setup started | version={VERSION}"));
        log.info(&format!("Database directory | {}", db_dir.display()));
        log.info(&format!("Core asset source | {}", base_url.trim_end_matches('/')));

        log.info(&format!(
            "Installing DeepPLV model and hallmark profiles | version={VERSION}"
        ));
        install_core_file(&db_dir, &work_dir, &base_url, "deepplv.safetensors", false, &log)?;
        install_core_file(
            &db_dir,
            &work_dir,
            &base_url,
            "svm_embedding_mean_max.safetensors",
            false,
            &log,
        )?;
        install_core_file(&db_dir, &work_dir, &base_url, "PLV_hallmarks.hmm", true, &log)?;
        install_core_file(&db_dir, &work_dir, &base_url, "MCP_nonPLV.hmm", true, &log)?;
        log.info("Core model and hallmark databases validated");

        install_pfam(&db_dir, &work_dir, &log)?;
        install_pgap(&db_dir, &work_dir, &log)?;

        let pgap_count = count_valid_pgap_hmms(&db_dir.join("hmm_PGAP"))?;
        log.info("Database setup is ready");
        log.info(&format!("Database directory | {}", db_dir.display()));
        log.info(&format!("Pfam | {}", db_dir.join("Pfam-A.hmm").display()));
        log.info(&format!(
            "PGAP | {pgap_count} HMM profiles | {}",
            db_dir.join("hmm_PGAP").display()
        ));
        log.info(&format!(
            "PGAP metadata | {}",
            db_dir.join("hmm_PGAP.tsv").display()
        ));
        log.info(&format!(
            "DeepPLV model | {}",
            db_dir.join("deepplv.safetensors").display()
        ));
        log.info(&format!(
            "Classifier | {}",
            db_dir.join("svm_embedding_mean_max.safetensors").display()
        ));
        log.info(&format!(
            "Hallmark profiles | {}, {}",
            db_dir.join("PLV_hallmarks.hmm").display(),
            db_dir.join("MCP_nonPLV.hmm").display()
        ));
        log.info("DeepPLV database setup completed successfully");
        Ok(())
    })();

    let _ = fs::remove_dir_all(&work_dir);
    result
}
