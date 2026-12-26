//! Timestamped stderr + file logging and interactive/redirected progress bar.

use chrono::Local;
use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::Mutex;

pub struct Logger {
    file: Mutex<Option<File>>,
}

impl Logger {
    pub fn stderr_only() -> Self {
        Self {
            file: Mutex::new(None),
        }
    }

    pub fn with_file(path: &Path) -> Result<Self, String> {
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("Cannot open log file {}: {e}", path.display()))?;
        Ok(Self {
            file: Mutex::new(Some(f)),
        })
    }

    pub fn close_file(&self) {
        if let Ok(mut guard) = self.file.lock() {
            if let Some(mut f) = guard.take() {
                let _ = f.flush();
            }
        }
    }

    pub fn log(&self, level: &str, msg: &str) {
        let ts = Local::now().format("%Y-%m-%d %H:%M:%S");
        let line = format!("{ts} [{level}] {msg}\n");
        let _ = io::stderr().write_all(line.as_bytes());
        let _ = io::stderr().flush();
        if let Ok(mut guard) = self.file.lock() {
            if let Some(f) = guard.as_mut() {
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
    }

    pub fn info(&self, msg: &str) {
        self.log("INFO", msg);
    }

    pub fn warning(&self, msg: &str) {
        self.log("WARNING", msg);
    }

    pub fn error(&self, msg: &str) {
        self.log("ERROR", msg);
    }
}

pub fn fmt_commas(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub struct ProgressBar<'a> {
    label: String,
    total: usize,
    count: usize,
    interactive: bool,
    last_drawn: isize,
    draw_interval: usize,
    next_report: usize,
    log: &'a Logger,
}

impl<'a> ProgressBar<'a> {
    pub fn new(label: &str, total: usize, log: &'a Logger) -> Self {
        let interactive = io::stderr().is_terminal();
        let draw_interval = (total / 200).max(1);
        let mut pb = Self {
            label: label.to_string(),
            total,
            count: 0,
            interactive,
            last_drawn: -1,
            draw_interval,
            next_report: 10,
            log,
        };
        if pb.total > 0 {
            if pb.interactive {
                pb.draw(true);
            } else {
                pb.log.info(&pb.line());
            }
        }
        pb
    }

    fn line(&self) -> String {
        let fraction = if self.total > 0 {
            (self.count as f64 / self.total as f64).min(1.0)
        } else {
            1.0
        };
        let width = 24usize;
        let filled = ((fraction * width as f64) as usize).min(width);
        let bar = format!("{}{}", "=".repeat(filled), " ".repeat(width - filled));
        format!(
            "{} [{}] {:5.1}% ({}/{})",
            self.label,
            bar,
            100.0 * fraction,
            fmt_commas(self.count),
            fmt_commas(self.total)
        )
    }

    fn draw(&mut self, force: bool) {
        if !self.interactive || self.total == 0 {
            return;
        }
        if !force
            && self.count != self.total
            && (self.count as isize - self.last_drawn) < self.draw_interval as isize
        {
            return;
        }
        let _ = write!(io::stderr(), "\r{}", self.line());
        let _ = io::stderr().flush();
        self.last_drawn = self.count as isize;
    }

    pub fn update(&mut self, amount: usize) {
        if self.total == 0 {
            return;
        }
        self.count = (self.count + amount).min(self.total);
        if self.interactive {
            self.draw(false);
        } else if self.count < self.total {
            let percent = 100.0 * (self.count as f64) / (self.total as f64);
            if percent >= self.next_report as f64 {
                self.log.info(&self.line());
                self.next_report = ((percent as usize / 10) + 1) * 10;
            }
        }
    }

    pub fn close(&mut self) {
        if self.interactive && self.total > 0 {
            let _ = write!(io::stderr(), "\r\x1b[2K");
            let _ = io::stderr().flush();
        }
        if self.total == 0 {
            self.log
                .info(&format!("{} | skipped (no eligible windows)", self.label));
        } else {
            self.log.info(&self.line());
        }
        self.interactive = false;
    }
}
