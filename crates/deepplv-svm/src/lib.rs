//! Pure-Rust StandardScaler + RBF-SVM (exact libsvm Platt + Wu-Lin-Weng multiclass
//! probability coupling) + optional calibrated OOD novelty detector.

pub mod npz;

use deepplv_nn::safetensors::SafeTensors;
use npz::{load_npz, NpyArray};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const FEATURE_NAME: &str = "embedding_mean_max";
pub const EXPECTED_DIM: usize = 768;

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        File::open(path).map_err(|e| format!("Failed to open {} for hashing: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Failed to read {} for hashing: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

#[derive(Debug, Clone)]
pub struct LineageClassifier {
    pub class_names: Vec<String>,
    pub source_sha256: Option<String>,
    pub file_sha256: String,
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub gamma: f64,
    pub n_support: Vec<usize>,
    pub sv_starts: Vec<usize>,
    /// Row-major `[total_sv, 768]`
    pub support_vectors: Vec<f64>,
    /// Row-major `[n_classes - 1, total_sv]`
    pub dual_coef: Vec<f64>,
    /// Length `n_classes * (n_classes - 1) / 2`
    pub intercept: Vec<f64>,
    pub prob_a: Vec<f64>,
    pub prob_b: Vec<f64>,
}

impl LineageClassifier {
    pub fn load(path: &Path) -> Result<Self, String> {
        let file_sha256 = sha256_file(path)?;
        let st = SafeTensors::load(path)?;
        let feature = st.meta("feature")?;
        if feature != FEATURE_NAME {
            return Err(format!("Expected {FEATURE_NAME}, found '{feature}'"));
        }
        let kernel = st.meta("kernel")?;
        if kernel != "rbf" {
            return Err(format!("Classifier must use RBF kernel, found '{kernel}'"));
        }
        let gamma: f64 = st
            .meta("gamma")?
            .parse()
            .map_err(|_| "Invalid gamma metadata in SVM model".to_string())?;
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(format!("Invalid gamma value: {gamma}"));
        }
        let class_names: Vec<String> = serde_json::from_str(st.meta("class_names")?)
            .map_err(|e| format!("Invalid class_names in SVM model: {e}"))?;
        let nr_class = class_names.len();
        if nr_class < 2 {
            return Err("SVM class_names must contain at least 2 unique classes".into());
        }

        let (m_shape, mean) = st.tensor_f64("scaler.mean")?;
        let (s_shape, scale) = st.tensor_f64("scaler.scale")?;
        if m_shape != [EXPECTED_DIM] || s_shape != [EXPECTED_DIM] {
            return Err("Scaler parameters must each contain 768 features".into());
        }
        if mean.iter().any(|v| !v.is_finite()) || scale.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("Scaler contains invalid or non-finite parameters".into());
        }

        let (ns_shape, n_support_i32) = st.tensor_i32("svm.n_support")?;
        if ns_shape != [nr_class] {
            return Err("svm.n_support shape does not match class count".into());
        }
        let n_support: Vec<usize> = n_support_i32.iter().map(|&v| v as usize).collect();
        let total_sv: usize = n_support.iter().sum();
        let mut sv_starts = Vec::with_capacity(nr_class);
        let mut acc = 0usize;
        for &c in &n_support {
            sv_starts.push(acc);
            acc += c;
        }

        let (sv_shape, support_vectors) = st.tensor_f64("svm.support_vectors")?;
        let (dc_shape, dual_coef) = st.tensor_f64("svm.dual_coef")?;
        let (ic_shape, intercept) = st.tensor_f64("svm.intercept")?;
        let (pa_shape, prob_a) = st.tensor_f64("svm.prob_a")?;
        let (pb_shape, prob_b) = st.tensor_f64("svm.prob_b")?;

        let n_pairs = nr_class * (nr_class - 1) / 2;
        if sv_shape != [total_sv, EXPECTED_DIM] {
            return Err(format!("Unexpected support_vectors shape {sv_shape:?}"));
        }
        if dc_shape != [nr_class - 1, total_sv] {
            return Err(format!("Unexpected dual_coef shape {dc_shape:?}"));
        }
        if ic_shape != [n_pairs] || pa_shape != [n_pairs] || pb_shape != [n_pairs] {
            return Err("Unexpected intercept/prob_a/prob_b shapes in SVM model".into());
        }

        Ok(Self {
            class_names,
            source_sha256: st.metadata.get("source_sha256").cloned(),
            file_sha256,
            mean,
            scale,
            gamma,
            n_support,
            sv_starts,
            support_vectors,
            dual_coef,
            intercept,
            prob_a,
            prob_b,
        })
    }

    pub fn transform_f32(&self, raw: &[f32]) -> Result<Vec<f64>, String> {
        if raw.len() != EXPECTED_DIM {
            return Err(format!(
                "Expected {EXPECTED_DIM}-dimensional feature vector, got {}",
                raw.len()
            ));
        }
        let mut out = Vec::with_capacity(EXPECTED_DIM);
        for i in 0..EXPECTED_DIM {
            let v = ((raw[i] as f64) - self.mean[i]) / self.scale[i];
            if !v.is_finite() {
                return Err("Scaled embeddings contain non-finite values".into());
            }
            out.push(v);
        }
        Ok(out)
    }

    pub fn transform_f64(&self, raw: &[f64]) -> Result<Vec<f64>, String> {
        if raw.len() != EXPECTED_DIM {
            return Err(format!(
                "Expected {EXPECTED_DIM}-dimensional feature vector, got {}",
                raw.len()
            ));
        }
        let mut out = Vec::with_capacity(EXPECTED_DIM);
        for i in 0..EXPECTED_DIM {
            let v = (raw[i] - self.mean[i]) / self.scale[i];
            if !v.is_finite() {
                return Err("Scaled embeddings contain non-finite values".into());
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Exact libsvm RBF `predict_proba` (Platt sigmoid + Wu, Lin & Weng 2004 pairwise coupling).
    pub fn predict_proba_scaled(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != EXPECTED_DIM {
            return Err("Invalid scaled feature length".into());
        }
        let k = self.class_names.len();
        let total_sv = self.support_vectors.len() / EXPECTED_DIM;

        // 1. RBF kernel evaluations: exp(-gamma * ||x - sv_m||^2)
        let mut kvalue = vec![0.0f64; total_sv];
        for m in 0..total_sv {
            let sv = &self.support_vectors[m * EXPECTED_DIM..(m + 1) * EXPECTED_DIM];
            let mut dist2 = 0.0f64;
            for d in 0..EXPECTED_DIM {
                let diff = x[d] - sv[d];
                dist2 += diff * diff;
            }
            kvalue[m] = (-self.gamma * dist2).exp();
        }

        // 2. Pairwise decision values (matches libsvm svm_predict_values / sklearn SVC)
        let mut pairwise_prob = vec![vec![0.0f64; k]; k];
        let min_prob = 1e-7f64;
        let mut p = 0usize;
        for i in 0..k {
            for j in (i + 1)..k {
                let mut sum = self.intercept[p];
                let si = self.sv_starts[i];
                let ci = self.n_support[i];
                let sj = self.sv_starts[j];
                let cj = self.n_support[j];
                let coef_i_row = &self.dual_coef[(j - 1) * total_sv..j * total_sv];
                let coef_j_row = &self.dual_coef[i * total_sv..(i + 1) * total_sv];

                for m in 0..ci {
                    sum += coef_i_row[si + m] * kvalue[si + m];
                }
                for m in 0..cj {
                    sum += coef_j_row[sj + m] * kvalue[sj + m];
                }

                let prob = sigmoid_predict(sum, self.prob_a[p], self.prob_b[p])
                    .clamp(min_prob, 1.0 - min_prob);
                pairwise_prob[i][j] = prob;
                pairwise_prob[j][i] = 1.0 - prob;
                p += 1;
            }
        }

        // 3. Multiclass probability coupling (libsvm multiclass_probability)
        Ok(multiclass_probability(k, &pairwise_prob))
    }
}

#[inline]
fn sigmoid_predict(decision_value: f64, a: f64, b: f64) -> f64 {
    let f_ap_b = decision_value * a + b;
    if f_ap_b >= 0.0 {
        (-f_ap_b).exp() / (1.0 + (-f_ap_b).exp())
    } else {
        1.0 / (1.0 + f_ap_b.exp())
    }
}

/// Exact port of libsvm's `multiclass_probability` (Wu, Lin & Weng, JMLR 2004).
fn multiclass_probability(k: usize, r: &[Vec<f64>]) -> Vec<f64> {
    let max_iter = 100usize.max(k);
    let eps = 0.005 / (k as f64);
    let mut q = vec![vec![0.0f64; k]; k];
    let mut p = vec![1.0 / (k as f64); k];
    let mut qp = vec![0.0f64; k];

    for t in 0..k {
        q[t][t] = 0.0;
        for j in 0..t {
            q[t][t] += r[j][t] * r[j][t];
            q[t][j] = q[j][t];
        }
        for j in (t + 1)..k {
            q[t][t] += r[j][t] * r[j][t];
            q[t][j] = -r[j][t] * r[t][j];
        }
    }

    for _iter in 0..max_iter {
        let mut p_qp = 0.0f64;
        for t in 0..k {
            qp[t] = 0.0;
            for j in 0..k {
                qp[t] += q[t][j] * p[j];
            }
            p_qp += p[t] * qp[t];
        }

        let mut max_error = 0.0f64;
        for t in 0..k {
            let error = (qp[t] - p_qp).abs();
            if error > max_error {
                max_error = error;
            }
        }
        if max_error < eps {
            break;
        }

        for t in 0..k {
            let diff = (-qp[t] + p_qp) / q[t][t];
            p[t] += diff;
            p_qp = (p_qp + diff * (diff * q[t][t] + 2.0 * qp[t])) / ((1.0 + diff) * (1.0 + diff));
            for j in 0..k {
                qp[j] = (qp[j] + diff * q[t][j]) / (1.0 + diff);
                p[j] /= 1.0 + diff;
            }
        }
    }
    p
}

/// Optional calibrated nearest-reference OOD detector (`lineage_reference.npz` + `lineage_ood.json`).
pub struct NoveltyReference {
    pub enabled: bool,
    members: HashMap<String, Vec<Vec<f64>>>,
    thresholds: HashMap<String, f64>,
}

impl NoveltyReference {
    pub fn load(db: &Path, classifier: &LineageClassifier) -> Result<Self, String> {
        let ref_path = db.join("lineage_reference.npz");
        let cal_path = db.join("lineage_ood.json");
        if !ref_path.exists() && !cal_path.exists() {
            return Ok(Self {
                enabled: false,
                members: HashMap::new(),
                thresholds: HashMap::new(),
            });
        }
        if !ref_path.is_file() || !cal_path.is_file() {
            return Err("OOD detection requires both lineage_reference.npz and lineage_ood.json".into());
        }

        let cal_text = std::fs::read_to_string(&cal_path)
            .map_err(|e| format!("Could not read OOD calibration file: {e}"))?;
        let cal: serde_json::Value = serde_json::from_str(&cal_text)
            .map_err(|e| format!("Could not parse OOD calibration JSON: {e}"))?;
        if cal.get("method").and_then(|v| v.as_str()) != Some("scaled_nearest_same_class_l2") {
            return Err("Unsupported OOD calibration method".into());
        }
        let expected_clf_sha = cal
            .get("classifier_sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let matches_file = expected_clf_sha == classifier.file_sha256;
        let matches_source = classifier
            .source_sha256
            .as_deref()
            .map(|s| s == expected_clf_sha)
            .unwrap_or(false);
        if !matches_file && !matches_source {
            return Err("OOD calibration classifier_sha256 differs from loaded SVM".into());
        }
        if cal.get("reference_sha256").and_then(|v| v.as_str()) != Some(sha256_file(&ref_path)?.as_str()) {
            return Err("OOD calibration reference_sha256 differs from reference NPZ".into());
        }
        let thresh_obj = cal
            .get("threshold_by_class")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "OOD calibration missing threshold_by_class".to_string())?;
        if thresh_obj.len() != classifier.class_names.len() {
            return Err("OOD calibration must contain one distance threshold per model class".into());
        }

        let mut thresholds = HashMap::new();
        for name in &classifier.class_names {
            let t = thresh_obj
                .get(name)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| format!("Invalid OOD threshold for {name}"))?;
            if !t.is_finite() || t <= 0.0 {
                return Err(format!("Invalid OOD threshold for {name}"));
            }
            thresholds.insert(name.clone(), t);
        }

        let arrays = load_npz(&ref_path)?;
        let ref_names = match arrays.get("lineage_names") {
            Some(NpyArray::Str { shape, data }) if shape.len() == 1 => data.clone(),
            _ => return Err("OOD reference requires 1D lineage_names array".into()),
        };
        if ref_names != classifier.class_names {
            return Err("OOD reference lineage_names must match SVM class order".into());
        }
        let (n_rows, raw_x): (usize, Vec<f64>) = match arrays.get("embedding_mean_max") {
            Some(NpyArray::F32 { shape, data }) if shape.len() == 2 && shape[1] == EXPECTED_DIM => {
                (shape[0], data.iter().map(|&v| v as f64).collect())
            }
            Some(NpyArray::F64 { shape, data }) if shape.len() == 2 && shape[1] == EXPECTED_DIM => {
                (shape[0], data.clone())
            }
            _ => return Err("Invalid OOD reference embeddings".into()),
        };
        let y: Vec<usize> = match arrays.get("y") {
            Some(NpyArray::I32 { shape, data }) if shape == &[n_rows] => {
                data.iter().map(|&v| v as usize).collect()
            }
            Some(NpyArray::I64 { shape, data }) if shape == &[n_rows] => {
                data.iter().map(|&v| v as usize).collect()
            }
            _ => return Err("Invalid OOD reference labels".into()),
        };

        let mut members: HashMap<String, Vec<Vec<f64>>> = HashMap::new();
        for name in &classifier.class_names {
            members.insert(name.clone(), Vec::new());
        }
        for r in 0..n_rows {
            let cls = y[r];
            if cls >= classifier.class_names.len() {
                return Err("Invalid OOD reference label index".into());
            }
            let scaled = classifier.transform_f64(&raw_x[r * EXPECTED_DIM..(r + 1) * EXPECTED_DIM])?;
            members
                .get_mut(&classifier.class_names[cls])
                .unwrap()
                .push(scaled);
        }
        for name in &classifier.class_names {
            if members[name].len() < 2 {
                return Err(format!("OOD reference must contain at least two sequences for {name}"));
            }
        }

        Ok(Self {
            enabled: true,
            members,
            thresholds,
        })
    }

    pub fn is_novel(&self, x_scaled: &[f64], name: &str) -> Result<bool, String> {
        if !self.enabled {
            return Ok(false);
        }
        let group = self
            .members
            .get(name)
            .ok_or_else(|| format!("No OOD reference is available for lineage {name}"))?;
        let mut min_dist2 = f64::INFINITY;
        for member in group {
            let mut d2 = 0.0f64;
            for i in 0..EXPECTED_DIM {
                let diff = x_scaled[i] - member[i];
                d2 += diff * diff;
            }
            if d2 < min_dist2 {
                min_dist2 = d2;
            }
        }
        Ok(min_dist2.sqrt() > self.thresholds[name])
    }
}
