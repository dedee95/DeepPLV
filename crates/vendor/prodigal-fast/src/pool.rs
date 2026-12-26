//! Minimal blocking work distribution on scoped std threads.
//!
//! No spin barriers: workers pull indices from an atomic counter and the
//! caller joins them. Oversubscription (e.g. `taskset -c 0 --threads 8`) only
//! costs context switches, never livelock.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Default worker count: the CPUs this process may actually run on.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Run `f(scratch, i)` for i in 0..n using up to `threads` workers, giving each
/// worker one reusable scratch state created by `init`. Collects results in order.
pub fn par_map_scratch<S, T, I, F>(n: usize, threads: usize, init: I, f: F) -> Vec<T>
where
    T: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> T + Sync,
{
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 || n <= 1 {
        let mut sc = init();
        return (0..n).map(|i| f(&mut sc, i)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let slot_ptr = SendPtr(slots.as_mut_ptr());
    std::thread::scope(|s| {
        for _ in 0..threads {
            let next = &next;
            let init = &init;
            let f = &f;
            let sp = &slot_ptr;
            s.spawn(move || {
                let mut sc = init();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let v = f(&mut sc, i);
                    // SAFETY: each index is claimed by exactly one worker.
                    unsafe { *sp.0.add(i) = Some(v) };
                }
            });
        }
    });
    slots.into_iter().map(|o| o.unwrap()).collect()
}

/// Run `f(i)` for i in 0..n using up to `threads` workers, collecting results in order.
pub fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    par_map_scratch(n, threads, || (), |_, i| f(i))
}

struct SendPtr<T>(*mut T);
unsafe impl<T> Sync for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}

/// Apply `f` to disjoint chunks of `data` in parallel.
pub fn par_chunks_mut<T: Send, F: Fn(&mut [T]) + Sync>(data: &mut [T], threads: usize, min_chunk: usize, f: F) {
    let n = data.len();
    let threads = threads.max(1);
    if threads <= 1 || n <= min_chunk {
        f(data);
        return;
    }
    let nchunks = (n.div_ceil(min_chunk)).min(threads * 4).max(1);
    let csize = n.div_ceil(nchunks);
    let chunks: Vec<&mut [T]> = data.chunks_mut(csize).collect();
    let nck = chunks.len();
    let cells: Vec<std::sync::Mutex<Option<&mut [T]>>> = chunks.into_iter().map(|c| std::sync::Mutex::new(Some(c))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(nck) {
            let next = &next;
            let cells = &cells;
            let f = &f;
            s.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= nck {
                    break;
                }
                let c = cells[i].lock().unwrap().take().unwrap();
                f(c);
            });
        }
    });
}

/// Optional stage profiler (PF_PROFILE=1 prints per-stage wall times).
pub mod prof {
    use std::sync::OnceLock;
    use std::time::Instant;
    static ON: OnceLock<bool> = OnceLock::new();
    pub fn on() -> bool {
        *ON.get_or_init(|| std::env::var_os("PF_PROFILE").is_some())
    }
    pub struct T(Instant, &'static str);
    pub fn t(name: &'static str) -> T {
        T(Instant::now(), name)
    }
    impl Drop for T {
        fn drop(&mut self) {
            if on() {
                eprintln!("[prof] {:<28} {:>9.3} ms", self.1, self.0.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static ACC: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
    pub const ACC_NAMES: [&str; 18] = ["meta: add+sort", "meta: orf_gc+coding", "meta: rbs/motif", "meta: start scores", "meta: overlap starts", "meta: finish+output", "meta: copy/reset", "meta: group precompute (once)", "meta: dprog", "meta: finish_coding", "  pre: per-node", "  pre: transpose", "  pre: edge sibs", "gpu: flatten (cpu, summed)", "gpu: run (blocking)", "gpu: merge", "-", "gpu: prep (wall)"];
    pub struct A(Option<Instant>, usize);
    #[inline]
    pub fn a(k: usize) -> A {
        A(if on() { Some(Instant::now()) } else { None }, k)
    }
    impl Drop for A {
        fn drop(&mut self) {
            if let Some(t0) = self.0 {
                ACC[self.1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }
    pub fn dump() {
        if on() {
            for k in 0..ACC.len() {
                let v = ACC[k].load(Ordering::Relaxed);
                if v > 0 {
                    eprintln!("[prof] {:<28} {:>9.3} ms (cpu, summed)", ACC_NAMES[k], v as f64 / 1e6);
                }
            }
        }
    }
}
