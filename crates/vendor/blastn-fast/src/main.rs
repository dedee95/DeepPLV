use std::process;

use blastn_fast::cli::{parse_args, print_help, print_version, CliAction};
use blastn_fast::cuda::CudaBackend;
use blastn_fast::engine::run_search;
use blastn_fast::simd::active_isa_name;

fn print_info() {
    println!("blastn-fast 0.2.0 (clean-room NCBI BLAST+ 2.9.0 blastn/megablast drop-in)");
    println!("Default device: cpu (0 MiB VRAM, zero CUDA initialization)");
    println!("CPU SIMD ISA: {}", active_isa_name());
    match CudaBackend::try_load(0) {
        Ok(b) => {
            println!(
                "Optional CUDA GPU: {} (CC {}.{}, {:.2} GiB VRAM, lib={})",
                b.device_name,
                b.cc_major,
                b.cc_minor,
                (b.vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                b.lib_path
            );
        }
        Err(e) => {
            println!("Optional CUDA GPU: unavailable ({e})");
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args) {
        Ok(CliAction::Help) => print_help(),
        Ok(CliAction::Version) => print_version(),
        Ok(CliAction::Info) => print_info(),
        Ok(CliAction::Run(opts)) => {
            if let Err(e) = run_search(&opts) {
                eprintln!("blastn-fast error: {e}");
                process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("blastn-fast error: {e}");
            process::exit(1);
        }
    }
}
