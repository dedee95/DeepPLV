//! Opt-in stage timers (`HMMER_FAST_PROFILE=1`): per-stage summed thread time, printed to
//! stderr at exit. Disabled cost is one relaxed load per call site.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub const SSV: usize = 0;
pub const BIAS: usize = 1;
pub const VIT: usize = 2;
pub const FWD: usize = 3;
pub const POST: usize = 4;
pub const GPU: usize = 5;
pub const GPU_WAIT: usize = 6;
pub const BUILD: usize = 7;
pub const OUTPUT: usize = 8;
pub const ENGINE: usize = 9;
pub const BCK: usize = 10;
pub const DDEC: usize = 11;
pub const STO: usize = 12;
pub const RESC: usize = 13;
pub const STO_FWD: usize = 14;
pub const RESC_FB: usize = 15;
pub const RESC_DEC: usize = 16;
pub const RESC_OA: usize = 17;
pub const RESC_ALI: usize = 18;
pub const STO_TR: usize = 19;
pub const STO_N2: usize = 20;
pub const STO_CL: usize = 21;
pub const GPU_REG: usize = 22;
const NAMES: [&str; 23] = ["ssv+msv", "bias", "viterbi", "forward", "bck+domains", "gpu(call)", "gpu(wait)", "model build", "output", "engine wall", " .backward", " .dom-decode", " .region-sto", " .rescore", "  .sto-fwd", "  .resc-fwdbck", "  .resc-decode", "  .resc-oa", "  .resc-ali+n2", "  .sto-traces", "  .sto-null2", "  .sto-cluster", "gpu regions"];

static NS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];
static CNT: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HMMER_FAST_PROFILE").is_some_and(|v| v != "0"))
}

#[inline]
pub fn start() -> Option<Instant> {
    if enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

#[inline]
pub fn add(stage: usize, t: Option<Instant>, n: u64) {
    if let Some(t) = t {
        NS[stage].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CNT[stage].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub fn add_ns(stage: usize, ns: u64, n: u64) {
    NS[stage].fetch_add(ns, Ordering::Relaxed);
    CNT[stage].fetch_add(n, Ordering::Relaxed);
}

pub fn report() {
    if !enabled() {
        return;
    }
    eprintln!("# hmmer-fast stage profile (summed thread seconds; count)");
    for (i, n) in NAMES.iter().enumerate() {
        let ns = NS[i].load(Ordering::Relaxed);
        if ns > 0 {
            eprintln!("#   {:<12} {:>10.3} s  {:>12}", n, ns as f64 * 1e-9, CNT[i].load(Ordering::Relaxed));
        }
    }
}

/// Adds the elapsed time to `stage` when dropped.
pub struct Timer(usize, Option<Instant>);
impl Timer {
    #[inline]
    pub fn new(stage: usize) -> Timer {
        Timer(stage, start())
    }
}
impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        add(self.0, self.1, 1);
    }
}
