//! Property tests for the clean-room SIMD filter kernels: every available ISA tier must give
//! exactly the scalar reference result (SSV xE, full MSV decision score, Viterbi filter score)
//! on random profiles and random sequences, including long models (several SIMD blocks) and
//! low-complexity sequences that overflow the 8-bit SSV range.

use hmmer_fast::hmm::HmmReader;
use hmmer_fast::model::ModelCtx;
use hmmer_fast::msv;
use hmmer_fast::simd::Isa;
use hmmer_fast::vit::{self, Target, VitWorkspace};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Random normalized distribution of n items; `peak` > 0 concentrates mass on one item.
fn dist(r: &mut Rng, n: usize, peak: f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| 0.05 + r.unit()).collect();
    if peak > 0.0 {
        let j = r.below(n);
        v[j] += peak * n as f64;
    }
    let s: f64 = v.iter().sum();
    v.iter().map(|x| x / s).collect()
}

fn neglog(p: f64) -> String {
    format!("{:.5}", -p.ln())
}

/// A syntactically valid HMMER3/f amino-acid model with random parameters.
fn random_hmm(r: &mut Rng, m: usize) -> String {
    let mut s = String::new();
    s.push_str("HMMER3/f [3.4 | Aug 2023]\n");
    s.push_str(&format!("NAME  rand{m}\nLENG  {m}\nALPH  amino\nRF    no\nMM    no\nCONS  yes\nCS    no\nMAP   no\n"));
    s.push_str("NSEQ  10\nEFFN  3.0\n");
    s.push_str("STATS LOCAL MSV       -9.9014  0.70957\nSTATS LOCAL VITERBI  -10.7224  0.70957\nSTATS LOCAL FORWARD   -4.1637  0.70957\n");
    s.push_str("HMM          A        C        D        E        F        G        H        I        K        L        M        N        P        Q        R        S        T        V        W        Y\n");
    s.push_str("            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n");
    let line = |v: &[f64]| v.iter().map(|&p| format!(" {:>8}", neglog(p))).collect::<String>();
    let compo = dist(r, 20, 0.0);
    s.push_str(&format!("  COMPO {}\n", line(&compo)));
    s.push_str(&format!("       {}\n", line(&dist(r, 20, 0.0))));
    let t0 = dist(r, 3, 4.0);
    let i0 = dist(r, 2, 0.0);
    s.push_str(&format!("       {} {} {} {} {} 0.00000        *\n", neglog(t0[0]), neglog(t0[1]), neglog(t0[2]), neglog(i0[0]), neglog(i0[1])));
    for k in 1..=m {
        let pk = 1.0 + 4.0 * r.unit();
        let mat = dist(r, 20, pk);
        s.push_str(&format!("  {:>5} {}      - x - - -\n", k, line(&mat)));
        s.push_str(&format!("       {}\n", line(&dist(r, 20, 0.0))));
        let tm = dist(r, 3, 6.0);
        let ti = dist(r, 2, 0.0);
        let td = dist(r, 2, 1.0);
        if k < m {
            s.push_str(&format!(
                "       {} {} {} {} {} {} {}\n",
                neglog(tm[0]), neglog(tm[1]), neglog(tm[2]), neglog(ti[0]), neglog(ti[1]), neglog(td[0]), neglog(td[1])
            ));
        } else {
            s.push_str(&format!("       {} {}        * {} {} 0.00000        *\n", neglog(tm[0] + tm[2]), neglog(tm[1]), neglog(ti[0]), neglog(ti[1])));
        }
    }
    s.push_str("//\n");
    s
}

/// Digital sequence with sentinels; `lowc` makes a low-complexity repeat (drives SSV overflow).
fn random_seq(r: &mut Rng, l: usize, lowc: bool) -> Vec<u8> {
    let mut d = Vec::with_capacity(l + 2);
    d.push(255);
    let nu = 1 + r.below(3);
    let unit: Vec<u8> = (0..nu).map(|_| r.below(20) as u8).collect();
    for i in 0..l {
        let x = if lowc { unit[i % unit.len()] } else if r.below(50) == 0 { 20 + r.below(9) as u8 } else { r.below(20) as u8 };
        // codes 20..28: gap/degenerate/special codes; keep only residue codes the readers emit
        d.push(match x {
            20 => 21,
            27 | 28 => 26,
            v => v,
        });
    }
    d.push(255);
    d
}

fn isas() -> Vec<Isa> {
    let mut v = vec![Isa::Portable];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            v.push(Isa::Avx2);
        }
        if is_x86_feature_detected!("avx512bw") {
            v.push(Isa::Avx512);
        }
    }
    v
}

#[test]
fn simd_kernels_match_scalar_references() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let lens = [1usize, 2, 7, 31, 32, 33, 64, 100, 257, 511, 900, 1700];
    let mut ncmp = 0usize;
    for (mi, &m) in lens.iter().enumerate() {
        let text = random_hmm(&mut r, m);
        let mut rdr = HmmReader::new(std::io::Cursor::new(text.into_bytes()), "rand.hmm");
        let hmm = rdr.read().unwrap_or_else(|e| panic!("parse random model M={m}: {}", e.0)).expect("one model");
        let seqs: Vec<Vec<u8>> = (0..24)
            .map(|j| {
                let l = 1 + r.below(if j % 5 == 0 { 3000 } else { 400 });
                random_seq(&mut r, l, j % 4 == 3)
            })
            .collect();
        let base = ModelCtx::new(mi, &hmm, Isa::Portable);
        let ref_xe: Vec<u8> = seqs.iter().map(|d| msv::ssv_xe_reference(&base.msv, d, d.len() - 2)).collect();
        let ref_vit: Vec<f32> = seqs.iter().map(|d| vit::vit_reference(&base.vit, d, d.len() - 2)).collect();
        let ref_score: Vec<f32> = seqs.iter().map(|d| base.msv.score(Isa::Portable, d, d.len() - 2)).collect();
        for isa in isas() {
            let ctx = ModelCtx::new(mi, &hmm, isa);
            for (j, d) in seqs.iter().enumerate() {
                let l = d.len() - 2;
                assert_eq!(msv::ssv_xe(&ctx.msv, isa, d, l), ref_xe[j], "SSV xE: {} M={m} L={l} seq {j}", isa.name());
                let sc = ctx.msv.score(isa, d, l);
                assert_eq!(sc.to_bits(), ref_score[j].to_bits(), "MSV score: {} M={m} L={l} seq {j}", isa.name());
                ncmp += 1;
            }
            let targets: Vec<Target> = seqs.iter().map(|d| Target { dsq: d, l: d.len() - 2 }).collect();
            let mut out = vec![0f32; targets.len()];
            vit::vit_batch(&ctx.vit, isa, &targets, &mut out, &mut VitWorkspace::default());
            for j in 0..seqs.len() {
                assert_eq!(out[j].to_bits(), ref_vit[j].to_bits(), "Viterbi: {} M={m} seq {j}", isa.name());
            }
            if msv::ssv_pair_supported(&ctx.msv, isa) {
                for j in (0..seqs.len()).step_by(2) {
                    let (d0, d1) = (&seqs[j], &seqs[j + 1]);
                    let (x0, x1) = msv::ssv_xe_pair(&ctx.msv, isa, d0, d0.len() - 2, d1, d1.len() - 2);
                    assert_eq!(x0, ref_xe[j], "SSV pair[0]: {} M={m} seq {j}", isa.name());
                    assert_eq!(x1, ref_xe[j + 1], "SSV pair[1]: {} M={m} seq {}", isa.name(), j + 1);
                }
            }
        }
    }
    assert!(ncmp > 0);
}

#[test]
fn v03_fwd_bck_pair_bias_and_stotrace_bit_identical() {
    use hmmer_fast::alphabet::KP;
    use hmmer_fast::bg::Bg;
    use hmmer_fast::easel::Randomness;
    use hmmer_fast::fwdback::{backward, backward_parser_pair, forward, forward_parser_pair, Omx, F4};
    use hmmer_fast::null2::{null2_by_domain_counts, null2_by_trace};
    use hmmer_fast::stotrace::{stochastic_trace, stochastic_trace_onthefly, ECache};
    use hmmer_fast::trace::{Trace, T_B, T_E};

    hmmer_fast::simd::hmmer_fp_init();
    let mut r = Rng(0x243f6a8885a308d3);
    for &m in &[17usize, 64, 129, 250] {
        let text = random_hmm(&mut r, m);
        let mut rdr = HmmReader::new(std::io::Cursor::new(text.into_bytes()), "rand.hmm");
        let hmm = rdr.read().unwrap().unwrap();
        let ctx = ModelCtx::new(0, &hmm, Isa::Avx2);

        // 1. Bg::filter_score_fast error bound vs exact filter_score
        let mut bg = Bg::new();
        bg.set_filter(ctx.m, &ctx.gm.compo);
        for &(len, lowc) in &[(12, false), (180, false), (450, true), (900, false)] {
            let dsq = random_seq(&mut r, len, lowc);
            bg.set_length(len);
            let exact = bg.filter_score(&dsq, len);
            let approx = bg.filter_score_fast(&dsq, len);
            let err = (len as f32) * 1e-4 + 1e-3;
            assert!(
                approx.is_finite() && (exact - approx).abs() <= err,
                "filter_score_fast bound violated M={m} L={len}: exact={exact} approx={approx} err={err}"
            );
        }

        // 2. 2-way AVX2 forward_parser_pair & backward_parser_pair bit-identical to 1-way
        let mut fb = ctx.fb.clone();
        let mut dpf2 = Vec::new();
        for &(l0, l1) in &[(300usize, 300usize), (410, 175), (95, 17)] {
            let d0 = random_seq(&mut r, l0, false);
            let d1 = random_seq(&mut r, l1, false);
            let (mut f0_ref, mut f1_ref) = (Omx::default(), Omx::default());
            let (mut b0_ref, mut b1_ref) = (Omx::default(), Omx::default());
            fb.reconfig_length(l0);
            let sc0_ref = forward(false, &d0, l0, &fb, &mut f0_ref);
            let bsc0_ref = backward(false, &d0, l0, &fb, &f0_ref, &mut b0_ref);
            fb.reconfig_length(l1);
            let sc1_ref = forward(false, &d1, l1, &fb, &mut f1_ref);
            let bsc1_ref = backward(false, &d1, l1, &fb, &f1_ref, &mut b1_ref);

            let (mut f0_2, mut f1_2) = (Omx::default(), Omx::default());
            let (mut b0_2, mut b1_2) = (Omx::default(), Omx::default());
            let (sc0_2, sc1_2) = forward_parser_pair(&d0, l0, &d1, l1, &mut fb, &mut f0_2, &mut f1_2, &mut dpf2);
            assert_eq!(sc0_2.to_bits(), sc0_ref.to_bits(), "fwd_pair sc0 M={m} L=({l0},{l1})");
            assert_eq!(sc1_2.to_bits(), sc1_ref.to_bits(), "fwd_pair sc1 M={m} L=({l0},{l1})");
            assert_eq!(
                f0_2.xmx[..(l0 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f0_ref.xmx[..(l0 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "fwd_pair xmx0 M={m}"
            );
            assert_eq!(
                f1_2.xmx[..(l1 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                f1_ref.xmx[..(l1 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "fwd_pair xmx1 M={m}"
            );

            let (bsc0_2, bsc1_2) = backward_parser_pair(&d0, l0, &d1, l1, &mut fb, &f0_2, &f1_2, &mut b0_2, &mut b1_2, &mut dpf2);
            assert_eq!(bsc0_2.to_bits(), bsc0_ref.to_bits(), "bck_pair sc0 M={m} L=({l0},{l1})");
            assert_eq!(bsc1_2.to_bits(), bsc1_ref.to_bits(), "bck_pair sc1 M={m} L=({l0},{l1})");
            assert_eq!(
                b0_2.xmx[..(l0 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b0_ref.xmx[..(l0 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "bck_pair xmx0 M={m}"
            );
            assert_eq!(
                b1_2.xmx[..(l1 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b1_ref.xmx[..(l1 + 1) * 6].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "bck_pair xmx1 M={m}"
            );
        }

        // 3. stochastic_trace_onthefly + null2_by_domain_counts bit-identical to stochastic_trace + null2_by_trace
        let l = 180usize;
        let dsq = random_seq(&mut r, l, false);
        fb.reconfig_multihit(l);
        let mut oxf = Omx::default();
        forward(true, &dsq, l, &fb, &mut oxf);
        let mut rng_ref = Randomness::new_fast(42);
        let mut rng_otf = Randomness::new_fast(42);
        let mut ec_ref = ECache::default();
        let mut ec_otf = ECache::default();
        ec_ref.reset(l);
        ec_otf.reset(l);
        let mut tr = Trace::default();
        let mut wrk = Omx::default();
        let mut doms = Vec::new();
        let mut pairs = Vec::new();
        let mut m_slots = vec![F4::ZERO; fb.q];
        let mut bits = vec![0u64; fb.q.div_ceil(64)];
        for sample in 0..25 {
            tr.reuse();
            stochastic_trace(&mut rng_ref, l, &fb, &oxf, &mut tr, &mut ec_ref);
            tr.index();
            let mut ref_n2s: Vec<[f32; KP]> = Vec::new();
            let mut zb = 0usize;
            for d in 0..tr.ndom {
                while tr.st[zb] != T_B {
                    zb += 1;
                }
                let mut ze = zb + 1;
                while tr.st[ze] != T_E {
                    ze += 1;
                }
                let mut n2 = [0f32; KP];
                null2_by_trace(&fb, &tr, zb, ze, &mut wrk, &mut n2);
                ref_n2s.push(n2);
                zb = ze + 1;
                let _ = d;
            }
            let mut otf_n2s: Vec<[f32; KP]> = Vec::new();
            stochastic_trace_onthefly(&mut rng_otf, l, &fb, &oxf, &mut ec_otf, &mut doms, &mut pairs, |_dom, ps, ld, _h| {
                let mut n2 = [0f32; KP];
                null2_by_domain_counts(&fb, ps, ld, true, &mut m_slots, &mut bits, &mut n2);
                otf_n2s.push(n2);
            });
            // onthefly walks backward, so reverse domain lists to compare against forward Trace order
            otf_n2s.reverse();
            assert_eq!(doms.len(), tr.ndom, "domain count mismatch M={m} sample={sample}");
            for (d, (dom, (rn, on))) in doms.iter().rev().zip(ref_n2s.iter().zip(&otf_n2s)).enumerate() {
                assert_eq!(dom.sqfrom, tr.sqfrom[d]);
                assert_eq!(dom.sqto, tr.sqto[d]);
                assert_eq!(dom.hmmfrom, tr.hmmfrom[d]);
                assert_eq!(dom.hmmto, tr.hmmto[d]);
                for x in 0..KP {
                    assert_eq!(on[x].to_bits(), rn[x].to_bits(), "null2 M={m} sample={sample} dom={d} x={x}");
                }
            }
        }
    }
}

#[test]
fn malformed_inputs_fail_fast() {
    // Malformed HMM header must return Err without panicking.
    let bad_hmm = b"NOT_A_HMMER_FILE\nNAME broken\n//\n";
    let mut rdr = HmmReader::new(std::io::Cursor::new(&bad_hmm[..]), "bad.hmm");
    assert!(rdr.read().is_err(), "expected Err on malformed HMM header");

    // Truncated HMM model must return Err.
    let trunc_hmm = b"HMMER3/f [3.4 | Aug 2023]\nNAME trunc\nLENG 5\nALPH amino\nHMM A C D\n";
    let mut rdr2 = HmmReader::new(std::io::Cursor::new(&trunc_hmm[..]), "trunc.hmm");
    assert!(rdr2.read().is_err(), "expected Err on truncated HMM");
}
