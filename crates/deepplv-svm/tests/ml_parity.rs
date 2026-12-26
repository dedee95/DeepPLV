use deepplv_nn::{DevicePreference, PlvModel};
use deepplv_svm::LineageClassifier;
use std::path::Path;
use std::time::Instant;

fn read_fasta(path: &Path) -> Vec<(String, String)> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    let mut name = String::new();
    let mut seq = String::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Some(h) = l.strip_prefix('>') {
            if !name.is_empty() {
                out.push((std::mem::take(&mut name), std::mem::take(&mut seq)));
            }
            name = h.split_whitespace().next().unwrap().to_string();
        } else {
            seq.push_str(&l.to_ascii_uppercase());
        }
    }
    if !name.is_empty() {
        out.push((name, seq));
    }
    out
}

#[test]
fn parity_against_pytorch_and_sklearn() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let golden_path = Path::new("/tmp/deepplv_ml_golden.json");
    let plv_fna = Path::new("/tmp/deepplv_py_baseline/rhinot.plv.fna");
    if !golden_path.is_file() || !plv_fna.is_file() {
        eprintln!("Skipping golden parity test (baseline files not found)");
        return;
    }

    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(golden_path).unwrap()).unwrap();
    let seqs = read_fasta(plv_fna);

    let model = PlvModel::load(&root.join("database/deepplv.safetensors"), DevicePreference::Auto)
        .expect("load deepplv.safetensors");
    let svm = LineageClassifier::load(&root.join("database/svm_embedding_mean_max.safetensors"))
        .expect("load svm_embedding_mean_max.safetensors");

    let w0 = seqs[0].1[..8192].as_bytes();
    let w1 = seqs[1].1[..4096].as_bytes();
    let w2 = seqs[2].1[..5000].as_bytes();
    let w3 = seqs[0].1[..300].as_bytes();
    let windows = vec![w0, w1, w2, w3];

    let probs_fwd = model.predict_plv_probabilities(&windows, false, 4).unwrap();
    let probs_rc = model.predict_plv_probabilities(&windows, true, 4).unwrap();

    let exp_fwd = golden["probs_fwd"].as_array().unwrap();
    let exp_rc = golden["probs_rc"].as_array().unwrap();
    for i in 0..4 {
        let df = (probs_fwd[i] as f64 - exp_fwd[i].as_f64().unwrap()).abs();
        let dr = (probs_rc[i] as f64 - exp_rc[i].as_f64().unwrap()).abs();
        println!(
            "win {i}: fwd rust={:.8} py={:.8} diff={:.2e} | rc rust={:.8} py={:.8} diff={:.2e}",
            probs_fwd[i],
            exp_fwd[i].as_f64().unwrap(),
            df,
            probs_rc[i],
            exp_rc[i].as_f64().unwrap(),
            dr
        );
        assert!(df < 1e-4, "fwd mismatch at {i}: {df}");
        assert!(dr < 1e-4, "rc mismatch at {i}: {dr}");
    }

    // Test full classify embeddings + SVM probabilities on first 2 PLVs
    let exp_svm = golden["svm_probs"].as_array().unwrap();
    for (idx, (_, s)) in seqs.iter().take(2).enumerate() {
        let (means, maxima) = model.extract_rc_embeddings(&[s.as_bytes()], 4).unwrap();
        let mut feat = Vec::with_capacity(768);
        feat.extend_from_slice(&means[0]);
        feat.extend_from_slice(&maxima[0]);
        if idx == 0 {
            let exp_head = golden["feat0_head"].as_array().unwrap();
            for j in 0..8 {
                let d = (feat[j] as f64 - exp_head[j].as_f64().unwrap()).abs();
                assert!(d < 1e-4, "feat0[{j}] diff={d}");
            }
        }
        let scaled = svm.transform_f32(&feat).unwrap();
        let probs = svm.predict_proba_scaled(&scaled).unwrap();
        let exp_row = exp_svm[idx].as_array().unwrap();
        for c in 0..5 {
            let d = (probs[c] - exp_row[c].as_f64().unwrap()).abs();
            println!(
                "plv {idx} class {c} ({}): rust={:.8} py={:.8} diff={:.2e}",
                svm.class_names[c],
                probs[c],
                exp_row[c].as_f64().unwrap(),
                d
            );
            assert!(d < 1e-4, "svm prob mismatch at plv {idx} class {c}: {d}");
        }
    }

    // Quick throughput benchmark: 64 x 8-kb windows RC-averaged on 4 threads
    let bench_wins: Vec<&[u8]> = vec![w0; 64];
    let t0 = Instant::now();
    let _ = model.predict_plv_probabilities(&bench_wins, true, 4).unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Benchmark 64x 8-kb RC windows (4 threads, {}): {:.3}s ({:.1} win/s; est 580 win = {:.2}s)",
        deepplv_nn::CPU_BACKEND_NAME,
        elapsed,
        64.0 / elapsed,
        elapsed * (580.0 / 64.0)
    );
}
