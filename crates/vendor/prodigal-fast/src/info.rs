//! `--info`: build, CPU and GPU capabilities.
use crate::pipeline::{Device, MetaModels, Options};

pub fn print_info(opt: &Options) {
    println!("prodigal-fast {} (Prodigal v{} compatible)", env!("CARGO_PKG_VERSION"), crate::pipeline::VERSION);
    println!("threads: {}", opt.threads);
    println!("cpu simd: {} (runtime CPUID dispatch; PF_SIMD=scalar|avx2 to cap)", crate::simd::level_name());
    if opt.device == Device::Cpu {
        println!("gpu: disabled (--device cpu)");
        return;
    }
    let mm = MetaModels::load();
    match crate::gpu::init(opt.device, true, Some(&mm)) {
        Some(g) => {
            println!("gpu: {} via {}", g.info, g.lib);
            println!("gpu use: metagenomic mode (-p meta) node scoring + DP for every (contig, model) pair; winners finished on the CPU");
        }
        None => println!("gpu: none usable (no CUDA library/driver/device) -> CPU"),
    }
}
