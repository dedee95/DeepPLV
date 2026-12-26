//! Pure-Rust CNN-BiLSTM inference engine for DeepPLV.
//!
//! Architecture matches `src/DeepPLV.py` and `src/DeepPLV_classify.py` exactly:
//! - CNNStem: Conv1d(6->a, k=15, s=4, p=7) + PositionLayerNorm + GELU + 4 ResidualConv blocks
//! - BiLSTMContext: 4-layer bidirectional LSTM (hidden_dim/2 per direction) + residual + LayerNorm
//! - Final LayerNorm + masked mean/max pooling
//! - SequenceHead: Linear(2*D->D) + GELU + Linear(D->4) + Softmax

pub mod gemm_backend;
pub mod gpu;
pub mod safetensors;

use gemm_backend::sgemm_nt;
pub use gemm_backend::BACKEND_NAME as CPU_BACKEND_NAME;
pub use gpu::{resolve_device, ActiveDevice, DevicePreference};
use rayon::prelude::*;
use safetensors::SafeTensors;
use std::path::Path;

pub const STRIDE: usize = 128;

extern "C" {
    fn erff(x: f32) -> f32;
}

#[inline(always)]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + unsafe { erff(x * std::f32::consts::FRAC_1_SQRT_2) })
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Encode ASCII DNA bases into token IDs (A=0, C=1, G=2, T=3, other=4).
pub fn encode_dna(seq: &[u8], rc: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    if rc {
        for &b in seq.iter().rev() {
            let tok = match b {
                b'A' | b'a' => 3,
                b'C' | b'c' => 2,
                b'G' | b'g' => 1,
                b'T' | b't' => 0,
                _ => 4,
            };
            out.push(tok);
        }
    } else {
        for &b in seq {
            let tok = match b {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' => 3,
                _ => 4,
            };
            out.push(tok);
        }
    }
    out
}

#[derive(Clone)]
struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormWeights {
    fn load(st: &SafeTensors, prefix: &str, expected_dim: usize) -> Result<Self, String> {
        let (ws, weight) = st.tensor_f32(&format!("{prefix}.weight"))?;
        let (bs, bias) = st.tensor_f32(&format!("{prefix}.bias"))?;
        if ws != [expected_dim] || bs != [expected_dim] {
            return Err(format!(
                "LayerNorm {prefix} expected shape [{expected_dim}], got {ws:?} / {bs:?}"
            ));
        }
        Ok(Self { weight, bias })
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], rows: usize) {
        let c = self.weight.len();
        debug_assert_eq!(x.len(), rows * c);
        for row in x.chunks_exact_mut(c) {
            let mut sum = 0.0f64;
            for &v in row.iter() {
                sum += v as f64;
            }
            let mean = (sum / c as f64) as f32;
            let mut var_sum = 0.0f64;
            for &v in row.iter() {
                let d = (v - mean) as f64;
                var_sum += d * d;
            }
            let inv_std = (1.0 / ((var_sum / c as f64) + 1e-5).sqrt()) as f32;
            for j in 0..c {
                row[j] = (row[j] - mean) * inv_std * self.weight[j] + self.bias[j];
            }
        }
    }
}

/// Conv1d weights stored in `[C_out, K * C_in]` layout (taps outer, channels inner)
/// to match `[L_out, K * C_in]` channel-last im2col rows.
#[derive(Clone)]
struct Conv1dWeights {
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    /// Shape `[c_out, kernel * c_in]`, row-major.
    weight: Vec<f32>,
}

impl Conv1dWeights {
    fn load(
        st: &SafeTensors,
        name: &str,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Self, String> {
        let (shape, raw) = st.tensor_f32(name)?;
        if shape != [c_out, c_in, kernel] {
            return Err(format!(
                "Conv1d {name} expected [{c_out}, {c_in}, {kernel}], got {shape:?}"
            ));
        }
        // Reorder from [c_out, c_in, kernel] to [c_out, kernel, c_in]
        let mut weight = vec![0.0f32; c_out * kernel * c_in];
        for o in 0..c_out {
            for ci in 0..c_in {
                for k in 0..kernel {
                    weight[(o * kernel + k) * c_in + ci] = raw[(o * c_in + ci) * kernel + k];
                }
            }
        }
        Ok(Self {
            c_in,
            c_out,
            kernel,
            stride,
            padding,
            weight,
        })
    }

    fn forward(
        &self,
        input: &[f32],
        batch: usize,
        l_in: usize,
        col_buf: &mut Vec<f32>,
        out_buf: &mut Vec<f32>,
    ) -> usize {
        let l_out = (l_in + 2 * self.padding - self.kernel) / self.stride + 1;
        let k_dim = self.kernel * self.c_in;
        let total_rows = batch * l_out;
        out_buf.resize(total_rows * self.c_out, 0.0);

        if self.kernel == 1 && self.stride == 1 && self.padding == 0 {
            sgemm_nt(total_rows, self.c_out, self.c_in, 1.0, input, &self.weight, 0.0, out_buf);
            return l_out;
        }

        col_buf.clear();
        col_buf.resize(total_rows * k_dim, 0.0);
        let c_in = self.c_in;
        let pad = self.padding as isize;
        let stride = self.stride as isize;
        let l_in_i = l_in as isize;

        for b in 0..batch {
            let in_b = &input[b * l_in * c_in..(b + 1) * l_in * c_in];
            for o in 0..l_out {
                let row_off = (b * l_out + o) * k_dim;
                let base_idx = (o as isize) * stride - pad;
                for k in 0..self.kernel {
                    let idx = base_idx + k as isize;
                    if idx >= 0 && idx < l_in_i {
                        let iu = idx as usize;
                        let dst = row_off + k * c_in;
                        col_buf[dst..dst + c_in].copy_from_slice(&in_b[iu * c_in..(iu + 1) * c_in]);
                    }
                }
            }
        }

        sgemm_nt(total_rows, self.c_out, k_dim, 1.0, col_buf, &self.weight, 0.0, out_buf);
        l_out
    }

    /// Specialized stem conv directly from DNA tokens `[batch][seq_len]` without materializing
    /// an intermediate `[batch, width, 6]` one-hot tensor.
    fn forward_from_tokens(
        &self,
        tokens: &[&[u8]],
        width: usize,
        col_buf: &mut Vec<f32>,
        out_buf: &mut Vec<f32>,
    ) -> usize {
        let batch = tokens.len();
        let l_out = (width + 2 * self.padding - self.kernel) / self.stride + 1;
        let k_dim = self.kernel * self.c_in;
        let total_rows = batch * l_out;
        col_buf.clear();
        col_buf.resize(total_rows * k_dim, 0.0);
        out_buf.resize(total_rows * self.c_out, 0.0);

        let pad = self.padding as isize;
        let stride = self.stride as isize;
        for (b, seq) in tokens.iter().enumerate() {
            let seq_len_i = seq.len() as isize;
            for o in 0..l_out {
                let row_off = (b * l_out + o) * k_dim;
                let base_idx = (o as isize) * stride - pad;
                for k in 0..self.kernel {
                    let idx = base_idx + k as isize;
                    if idx >= 0 && idx < seq_len_i {
                        let tok = seq[idx as usize];
                        if tok < 6 {
                            col_buf[row_off + k * 6 + tok as usize] = 1.0;
                        }
                    }
                }
            }
        }

        sgemm_nt(total_rows, self.c_out, k_dim, 1.0, col_buf, &self.weight, 0.0, out_buf);
        l_out
    }
}

#[derive(Clone)]
struct ResidualConvWeights {
    conv1: Conv1dWeights,
    norm1: LayerNormWeights,
    conv2: Conv1dWeights,
    norm2: LayerNormWeights,
    skip: Option<Conv1dWeights>,
}

impl ResidualConvWeights {
    fn load(
        st: &SafeTensors,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        stride: usize,
    ) -> Result<Self, String> {
        let skip = if c_in == c_out && stride == 1 {
            None
        } else {
            Some(Conv1dWeights::load(
                st,
                &format!("{prefix}.skip.weight"),
                c_in,
                c_out,
                1,
                stride,
                0,
            )?)
        };
        Ok(Self {
            conv1: Conv1dWeights::load(
                st,
                &format!("{prefix}.conv1.weight"),
                c_in,
                c_out,
                7,
                stride,
                3,
            )?,
            norm1: LayerNormWeights::load(st, &format!("{prefix}.norm1.norm"), c_out)?,
            conv2: Conv1dWeights::load(
                st,
                &format!("{prefix}.conv2.weight"),
                c_out,
                c_out,
                5,
                1,
                2,
            )?,
            norm2: LayerNormWeights::load(st, &format!("{prefix}.norm2.norm"), c_out)?,
            skip,
        })
    }

    fn forward(
        &self,
        x: &[f32],
        batch: usize,
        l_in: usize,
        valid_out: &[usize],
        col: &mut Vec<f32>,
        tmp1: &mut Vec<f32>,
        tmp2: &mut Vec<f32>,
    ) -> usize {
        let c_out = self.conv1.c_out;
        let l_out = self.conv1.forward(x, batch, l_in, col, tmp1);
        self.norm1.apply_inplace(tmp1, batch * l_out);
        for v in tmp1.iter_mut() {
            *v = gelu_exact(*v);
        }
        zero_padded(tmp1, batch, l_out, c_out, valid_out);

        self.conv2.forward(tmp1, batch, l_out, col, tmp2);
        self.norm2.apply_inplace(tmp2, batch * l_out);

        if let Some(skip) = &self.skip {
            skip.forward(x, batch, l_in, col, tmp1);
            for (dst, &s) in tmp2.iter_mut().zip(tmp1.iter()) {
                *dst = gelu_exact(*dst + s);
            }
        } else {
            for (dst, &s) in tmp2.iter_mut().zip(x) {
                *dst = gelu_exact(*dst + s);
            }
        }
        zero_padded(tmp2, batch, l_out, c_out, valid_out);
        l_out
    }
}

#[inline]
fn zero_padded(buf: &mut [f32], batch: usize, len: usize, channels: usize, valid: &[usize]) {
    for (b, &vlen) in valid.iter().enumerate().take(batch) {
        if vlen < len {
            let start = (b * len + vlen) * channels;
            let end = (b + 1) * len * channels;
            buf[start..end].fill(0.0);
        }
    }
}

#[derive(Clone)]
struct LstmDirectionWeights {
    input_size: usize,
    hidden_size: usize,
    /// `[4 * hidden_size, input_size]`
    w_ih: Vec<f32>,
    /// `[4 * hidden_size, hidden_size]`
    w_hh: Vec<f32>,
    /// `bias_ih + bias_hh`, `[4 * hidden_size]`
    bias: Vec<f32>,
}

impl LstmDirectionWeights {
    fn load(
        st: &SafeTensors,
        layer: usize,
        reverse: bool,
        input_size: usize,
        hidden_size: usize,
    ) -> Result<Self, String> {
        let suf = if reverse { "_reverse" } else { "" };
        let (s_ih, w_ih) = st.tensor_f32(&format!("context.rnn.weight_ih_l{layer}{suf}"))?;
        let (s_hh, w_hh) = st.tensor_f32(&format!("context.rnn.weight_hh_l{layer}{suf}"))?;
        let (s_bih, b_ih) = st.tensor_f32(&format!("context.rnn.bias_ih_l{layer}{suf}"))?;
        let (s_bhh, b_hh) = st.tensor_f32(&format!("context.rnn.bias_hh_l{layer}{suf}"))?;
        let g = 4 * hidden_size;
        if s_ih != [g, input_size] || s_hh != [g, hidden_size] || s_bih != [g] || s_bhh != [g] {
            return Err(format!("Unexpected LSTM weight shapes at layer {layer}{suf}"));
        }
        let bias = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
        Ok(Self {
            input_size,
            hidden_size,
            w_ih,
            w_hh,
            bias,
        })
    }

    /// Run one LSTM direction over an equal-length batch `[batch, t_len, input_size]`,
    /// writing outputs into `out[b, t, out_col_offset .. out_col_offset + hidden_size]`.
    fn run_batch(
        &self,
        x: &[f32],
        batch: usize,
        t_len: usize,
        reverse: bool,
        out: &mut [f32],
        out_stride: usize,
        out_col_offset: usize,
        gates_x: &mut Vec<f32>,
        gates_h: &mut Vec<f32>,
        h_state: &mut Vec<f32>,
        c_state: &mut Vec<f32>,
    ) {
        let h_dim = self.hidden_size;
        let g_dim = 4 * h_dim;
        let bt = batch * t_len;

        // 1. Precompute input projections for all (b, t) in one SGEMM: [B*T, I] @ [4H, I]^T
        gates_x.resize(bt * g_dim, 0.0);
        sgemm_nt(bt, g_dim, self.input_size, 1.0, x, &self.w_ih, 0.0, gates_x);

        // Add combined bias to every (b, t) row
        for row in gates_x.chunks_exact_mut(g_dim) {
            for j in 0..g_dim {
                row[j] += self.bias[j];
            }
        }

        // 2. Recurrent loop over timesteps
        h_state.clear();
        h_state.resize(batch * h_dim, 0.0);
        c_state.clear();
        c_state.resize(batch * h_dim, 0.0);
        gates_h.resize(batch * g_dim, 0.0);

        for step_idx in 0..t_len {
            let t = if reverse { t_len - 1 - step_idx } else { step_idx };
            if step_idx > 0 {
                sgemm_nt(batch, g_dim, h_dim, 1.0, h_state, &self.w_hh, 0.0, gates_h);
            } else {
                gates_h.fill(0.0);
            }

            for b in 0..batch {
                let gx = &gates_x[(b * t_len + t) * g_dim..(b * t_len + t + 1) * g_dim];
                let gh = &gates_h[b * g_dim..(b + 1) * g_dim];
                let h_row = &mut h_state[b * h_dim..(b + 1) * h_dim];
                let c_row = &mut c_state[b * h_dim..(b + 1) * h_dim];
                let dst_off = (b * t_len + t) * out_stride + out_col_offset;
                let dst = &mut out[dst_off..dst_off + h_dim];

                for j in 0..h_dim {
                    let i_gate = sigmoid(gx[j] + gh[j]);
                    let f_gate = sigmoid(gx[h_dim + j] + gh[h_dim + j]);
                    let g_gate = (gx[2 * h_dim + j] + gh[2 * h_dim + j]).tanh();
                    let o_gate = sigmoid(gx[3 * h_dim + j] + gh[3 * h_dim + j]);
                    let c_new = f_gate * c_row[j] + i_gate * g_gate;
                    let h_new = o_gate * c_new.tanh();
                    c_row[j] = c_new;
                    h_row[j] = h_new;
                    dst[j] = h_new;
                }
            }
        }
    }
}

#[derive(Clone)]
struct LinearWeights {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LinearWeights {
    fn load(st: &SafeTensors, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Self, String> {
        let (ws, weight) = st.tensor_f32(&format!("{prefix}.weight"))?;
        let (bs, bias) = st.tensor_f32(&format!("{prefix}.bias"))?;
        if ws != [out_dim, in_dim] || bs != [out_dim] {
            return Err(format!(
                "Linear {prefix} expected [{out_dim}, {in_dim}]/[{out_dim}], got {ws:?}/{bs:?}"
            ));
        }
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    fn forward(&self, x: &[f32], batch: usize, out: &mut Vec<f32>) {
        out.resize(batch * self.out_dim, 0.0);
        sgemm_nt(batch, self.out_dim, self.in_dim, 1.0, x, &self.weight, 0.0, out);
        for row in out.chunks_exact_mut(self.out_dim) {
            for j in 0..self.out_dim {
                row[j] += self.bias[j];
            }
        }
    }
}

#[derive(Default)]
struct Scratch {
    col: Vec<f32>,
    act_a: Vec<f32>,
    act_b: Vec<f32>,
    tmp1: Vec<f32>,
    tmp2: Vec<f32>,
    lstm_a: Vec<f32>,
    lstm_b: Vec<f32>,
    gates_x: Vec<f32>,
    gates_h: Vec<f32>,
    h_state: Vec<f32>,
    c_state: Vec<f32>,
    feat: Vec<f32>,
    head_h: Vec<f32>,
    logits: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ModelMetadata {
    pub channels: [usize; 4],
    pub hidden_dim: usize,
    pub layers: usize,
    pub max_window: usize,
    pub epoch: String,
    pub class_names: Vec<String>,
    pub plv_index: usize,
}

pub struct PlvModel {
    pub meta: ModelMetadata,
    pub device: ActiveDevice,
    stem_conv: Conv1dWeights,
    stem_norm: LayerNormWeights,
    same: ResidualConvWeights,
    down16: ResidualConvWeights,
    down64: ResidualConvWeights,
    down128: ResidualConvWeights,
    lstm_layers: Vec<(LstmDirectionWeights, LstmDirectionWeights)>,
    context_norm: LayerNormWeights,
    final_norm: LayerNormWeights,
    head_fc1: LinearWeights,
    head_fc2: LinearWeights,
    pool_cache: std::sync::Mutex<Option<(usize, rayon::ThreadPool)>>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    gpu_model: Option<gpu::candle_backend::CandleModel>,
}

pub struct BatchOutputs {
    pub mean: Vec<Vec<f32>>,
    pub max: Vec<Vec<f32>>,
    pub logits: Vec<[f32; 4]>,
}

impl PlvModel {
    pub fn load(path: &Path, pref: DevicePreference) -> Result<Self, String> {
        let st = SafeTensors::load(path)?;
        let arch = st.meta("architecture")?;
        if arch != "cnn_bilstm" {
            return Err(format!("Checkpoint architecture '{arch}' is not cnn_bilstm"));
        }
        let strategy = st.meta("strategy")?;
        let positive = st.meta("positive_label")?;
        if strategy != "multiclass" || positive != "PLV" {
            return Err("Use the selected multiclass CNN-BiLSTM PLV checkpoint".into());
        }
        let channels_vec: Vec<usize> = serde_json::from_str(st.meta("channels")?)
            .map_err(|e| format!("Invalid channels metadata: {e}"))?;
        if channels_vec.len() != 4 || channels_vec.iter().any(|&c| c == 0) {
            return Err("Checkpoint model.channels must contain four positive integers".into());
        }
        let channels = [channels_vec[0], channels_vec[1], channels_vec[2], channels_vec[3]];
        let hidden_dim: usize = st
            .meta("hidden_dim")?
            .parse()
            .map_err(|_| "Invalid hidden_dim metadata".to_string())?;
        let layers: usize = st
            .meta("layers")?
            .parse()
            .map_err(|_| "Invalid layers metadata".to_string())?;
        let max_window: usize = st
            .meta("max_window")?
            .parse()
            .map_err(|_| "Invalid max_window metadata".to_string())?;
        if max_window < STRIDE || max_window % STRIDE != 0 {
            return Err(format!("Invalid checkpoint max_window: {max_window}"));
        }
        if hidden_dim == 0 || hidden_dim % 2 != 0 || layers < 1 || channels[3] != hidden_dim {
            return Err("Invalid hidden_dim / layers / channels combination".into());
        }
        let class_names: Vec<String> = serde_json::from_str(
            st.metadata
                .get("class_names")
                .map(|s| s.as_str())
                .unwrap_or("[\"NCLDV\",\"PLV\",\"Polintoviricetes\",\"Virophage\"]"),
        )
        .map_err(|e| format!("Invalid class_names metadata: {e}"))?;
        let plv_index = class_names
            .iter()
            .position(|c| c == "PLV")
            .ok_or_else(|| "Class list does not contain PLV".to_string())?;
        let epoch = st.metadata.get("epoch").cloned().unwrap_or_default();

        let [a, b, c, d] = channels;
        let stem_conv = Conv1dWeights::load(&st, "stem.conv.weight", 6, a, 15, 4, 7)?;
        let stem_norm = LayerNormWeights::load(&st, "stem.norm.norm", a)?;
        let same = ResidualConvWeights::load(&st, "stem.same", a, a, 1)?;
        let down16 = ResidualConvWeights::load(&st, "stem.down16", a, b, 4)?;
        let down64 = ResidualConvWeights::load(&st, "stem.down64", b, c, 4)?;
        let down128 = ResidualConvWeights::load(&st, "stem.down128", c, d, 2)?;

        let mut lstm_layers = Vec::with_capacity(layers);
        for l in 0..layers {
            let fwd = LstmDirectionWeights::load(&st, l, false, d, d / 2)?;
            let rev = LstmDirectionWeights::load(&st, l, true, d, d / 2)?;
            lstm_layers.push((fwd, rev));
        }

        let context_norm = LayerNormWeights::load(&st, "context.norm", d)?;
        let final_norm = LayerNormWeights::load(&st, "norm", d)?;
        let head_fc1 = LinearWeights::load(&st, "head.classifier.0", 2 * d, d)?;
        let head_fc2 = LinearWeights::load(&st, "head.classifier.3", d, 4)?;

        let device = resolve_device(pref)?;
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let gpu_model = match device {
            ActiveDevice::Cpu => None,
            ActiveDevice::Cuda(_) | ActiveDevice::Metal(_) => {
                Some(gpu::candle_backend::CandleModel::load(path, device, d, layers)?)
            }
        };

        Ok(Self {
            meta: ModelMetadata {
                channels,
                hidden_dim,
                layers,
                max_window,
                epoch,
                class_names,
                plv_index,
            },
            device,
            stem_conv,
            stem_norm,
            same,
            down16,
            down64,
            down128,
            lstm_layers,
            context_norm,
            final_norm,
            head_fc1,
            head_fc2,
            pool_cache: std::sync::Mutex::new(None),
            #[cfg(any(feature = "cuda", feature = "metal"))]
            gpu_model,
        })
    }

    /// Run a batch of equal-length encoded DNA sequences on the CPU engine.
    fn forward_cpu_equal_len(
        &self,
        seqs: &[&[u8]],
        ws: &mut Scratch,
    ) -> BatchOutputs {
        let batch = seqs.len();
        debug_assert!(batch > 0);
        let seq_len = seqs[0].len();
        debug_assert!(seqs.iter().all(|s| s.len() == seq_len));
        let width = seq_len.div_ceil(STRIDE) * STRIDE;
        let valid4 = vec![seq_len.div_ceil(4); batch];
        let valid16 = vec![seq_len.div_ceil(16); batch];
        let valid64 = vec![seq_len.div_ceil(64); batch];
        let valid128 = vec![seq_len.div_ceil(128); batch];

        // 1. Stem initial conv directly from DNA token IDs
        let l4 = self.stem_conv.forward_from_tokens(seqs, width, &mut ws.col, &mut ws.act_a);
        self.stem_norm.apply_inplace(&mut ws.act_a, batch * l4);
        for v in &mut ws.act_a {
            *v = gelu_exact(*v);
        }
        zero_padded(&mut ws.act_a, batch, l4, self.meta.channels[0], &valid4);

        // 2. ResidualConv blocks (ping-pong between act_a and tmp2)
        let l4 = self.same.forward(&ws.act_a, batch, l4, &valid4, &mut ws.col, &mut ws.tmp1, &mut ws.tmp2);
        std::mem::swap(&mut ws.act_a, &mut ws.tmp2);

        let l16 = self.down16.forward(&ws.act_a, batch, l4, &valid16, &mut ws.col, &mut ws.tmp1, &mut ws.tmp2);
        std::mem::swap(&mut ws.act_a, &mut ws.tmp2);

        let l64 = self.down64.forward(&ws.act_a, batch, l16, &valid64, &mut ws.col, &mut ws.tmp1, &mut ws.tmp2);
        std::mem::swap(&mut ws.act_a, &mut ws.tmp2);

        let l128 = self.down128.forward(&ws.act_a, batch, l64, &valid128, &mut ws.col, &mut ws.tmp1, &mut ws.tmp2);
        std::mem::swap(&mut ws.act_b, &mut ws.tmp2); // act_b holds stem tokens [B, T, D]

        // 3. 4-layer BiLSTM over T = l128 (= valid128 since width = ceil(seq_len/128)*128)
        let d = self.meta.hidden_dim;
        let h_half = d / 2;
        let bt_d = batch * l128 * d;
        ws.lstm_a.clear();
        ws.lstm_a.extend_from_slice(&ws.act_b[..bt_d]);
        ws.lstm_b.resize(bt_d, 0.0);

        for (fwd, rev) in &self.lstm_layers {
            fwd.run_batch(
                &ws.lstm_a,
                batch,
                l128,
                false,
                &mut ws.lstm_b,
                d,
                0,
                &mut ws.gates_x,
                &mut ws.gates_h,
                &mut ws.h_state,
                &mut ws.c_state,
            );
            rev.run_batch(
                &ws.lstm_a,
                batch,
                l128,
                true,
                &mut ws.lstm_b,
                d,
                h_half,
                &mut ws.gates_x,
                &mut ws.gates_h,
                &mut ws.h_state,
                &mut ws.c_state,
            );
            std::mem::swap(&mut ws.lstm_a, &mut ws.lstm_b);
        }

        // Residual connection + context.norm + model.norm
        for i in 0..bt_d {
            ws.lstm_a[i] += ws.act_b[i];
        }
        self.context_norm.apply_inplace(&mut ws.lstm_a, batch * l128);
        self.final_norm.apply_inplace(&mut ws.lstm_a, batch * l128);

        // 4. Mean + Max pooling over T = l128
        ws.feat.resize(batch * 2 * d, 0.0);
        let mut means = Vec::with_capacity(batch);
        let mut maxima = Vec::with_capacity(batch);
        let inv_t = 1.0f32 / (l128.max(1) as f32);

        for b in 0..batch {
            let mut mean_vec = vec![0.0f32; d];
            let mut max_vec = vec![f32::NEG_INFINITY; d];
            for t in 0..l128 {
                let off = (b * l128 + t) * d;
                let row = &ws.lstm_a[off..off + d];
                for j in 0..d {
                    let v = row[j];
                    mean_vec[j] += v;
                    if v > max_vec[j] {
                        max_vec[j] = v;
                    }
                }
            }
            for j in 0..d {
                mean_vec[j] *= inv_t;
            }
            let foff = b * 2 * d;
            ws.feat[foff..foff + d].copy_from_slice(&mean_vec);
            ws.feat[foff + d..foff + 2 * d].copy_from_slice(&max_vec);
            means.push(mean_vec);
            maxima.push(max_vec);
        }

        // 5. SequenceHead MLP
        self.head_fc1.forward(&ws.feat, batch, &mut ws.head_h);
        for v in &mut ws.head_h {
            *v = gelu_exact(*v);
        }
        self.head_fc2.forward(&ws.head_h, batch, &mut ws.logits);

        let mut logits = Vec::with_capacity(batch);
        for b in 0..batch {
            let o = b * 4;
            logits.push([
                ws.logits[o],
                ws.logits[o + 1],
                ws.logits[o + 2],
                ws.logits[o + 3],
            ]);
        }

        BatchOutputs {
            mean: means,
            max: maxima,
            logits,
        }
    }

    /// Forward pass on arbitrary-length encoded sequences (automatically groups equal lengths
    /// for optimal GEMM batching and distributes across CPU threads or GPU).
    pub fn forward_encoded(&self, encoded: &[Vec<u8>], threads: usize) -> Result<BatchOutputs, String> {
        if encoded.is_empty() {
            return Ok(BatchOutputs {
                mean: Vec::new(),
                max: Vec::new(),
                logits: Vec::new(),
            });
        }

        // Group indices by sequence length so every batch has zero cross-sequence padding waste.
        let mut by_len: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, seq) in encoded.iter().enumerate() {
            if seq.is_empty() {
                return Err("Cannot run inference on an empty DNA sequence".into());
            }
            by_len.entry(seq.len()).or_default().push(i);
        }

        let n = encoded.len();
        let mut out_mean: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut out_max: Vec<Option<Vec<f32>>> = vec![None; n];
        let mut out_logits: Vec<[f32; 4]> = vec![[0.0; 4]; n];

        #[cfg(any(feature = "cuda", feature = "metal"))]
        if let Some(gpu_model) = &self.gpu_model {
            for (_len, indices) in by_len {
                for chunk in indices.chunks(16) {
                    let sub: Vec<Vec<u8>> = chunk.iter().map(|&i| encoded[i].clone()).collect();
                    let (means, maxima, logits) = gpu_model.forward_equal_len_batch(&sub)?;
                    for ((&orig_i, m), (mx, lg)) in chunk
                        .iter()
                        .zip(means)
                        .zip(maxima.into_iter().zip(logits))
                    {
                        out_mean[orig_i] = Some(m);
                        out_max[orig_i] = Some(mx);
                        out_logits[orig_i] = lg;
                    }
                }
            }
            return Ok(BatchOutputs {
                mean: out_mean.into_iter().map(|x| x.unwrap()).collect(),
                max: out_max.into_iter().map(|x| x.unwrap()).collect(),
                logits: out_logits,
            });
        }

        // CPU path: use adaptive micro-batching to keep GEMM saturated while bounding scratch RAM.
        let mut tasks: Vec<Vec<usize>> = Vec::new();
        for (len, indices) in by_len {
            let micro_batch = if len > 8192 { 1 } else { 4 };
            for chunk in indices.chunks(micro_batch) {
                tasks.push(chunk.to_vec());
            }
        }

        let n_tasks = tasks.len();
        let use_par = threads > 1 && n_tasks > 1;
        let run_tasks = || -> Vec<(Vec<usize>, BatchOutputs)> {
            if !use_par {
                let mut ws = Scratch::default();
                tasks
                    .into_iter()
                    .map(|idxs| {
                        let refs: Vec<&[u8]> = idxs.iter().map(|&i| encoded[i].as_slice()).collect();
                        let res = self.forward_cpu_equal_len(&refs, &mut ws);
                        (idxs, res)
                    })
                    .collect()
            } else {
                tasks
                    .into_par_iter()
                    .map_init(Scratch::default, |ws, idxs| {
                        let refs: Vec<&[u8]> = idxs.iter().map(|&i| encoded[i].as_slice()).collect();
                        let res = self.forward_cpu_equal_len(&refs, ws);
                        (idxs, res)
                    })
                    .collect()
            }
        };

        let results = if use_par {
            let mut guard = self.pool_cache.lock().unwrap();
            let needs_rebuild = match guard.as_ref() {
                Some((n, _)) => *n != threads,
                None => true,
            };
            if needs_rebuild {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| format!("Failed to build inference thread pool: {e}"))?;
                *guard = Some((threads, pool));
            }
            guard.as_ref().unwrap().1.install(run_tasks)
        } else {
            run_tasks()
        };

        for (idxs, bo) in results {
            for ((orig_i, m), (mx, lg)) in idxs
                .into_iter()
                .zip(bo.mean)
                .zip(bo.max.into_iter().zip(bo.logits))
            {
                out_mean[orig_i] = Some(m);
                out_max[orig_i] = Some(mx);
                out_logits[orig_i] = lg;
            }
        }

        Ok(BatchOutputs {
            mean: out_mean.into_iter().map(|x| x.unwrap()).collect(),
            max: out_max.into_iter().map(|x| x.unwrap()).collect(),
            logits: out_logits,
        })
    }

    /// Compute PLV probabilities for a slice of DNA strings (with optional reverse-complement averaging).
    pub fn predict_plv_probabilities(
        &self,
        sequences: &[&[u8]],
        rc_average: bool,
        threads: usize,
    ) -> Result<Vec<f32>, String> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let plv_idx = self.meta.plv_index;
        if !rc_average {
            let enc: Vec<Vec<u8>> = sequences.iter().map(|s| encode_dna(s, false)).collect();
            let out = self.forward_encoded(&enc, threads)?;
            return Ok(out.logits.iter().map(|lg| softmax4(lg)[plv_idx]).collect());
        }

        // Pack forward + reverse-complement together so they share one parallel pass!
        let n = sequences.len();
        let mut combined = Vec::with_capacity(2 * n);
        for s in sequences {
            combined.push(encode_dna(s, false));
        }
        for s in sequences {
            combined.push(encode_dna(s, true));
        }
        let out = self.forward_encoded(&combined, threads)?;
        let mut probs = Vec::with_capacity(n);
        for i in 0..n {
            let pf = softmax4(&out.logits[i])[plv_idx];
            let pr = softmax4(&out.logits[n + i])[plv_idx];
            probs.push(0.5 * (pf + pr));
        }
        Ok(probs)
    }

    /// Compute RC-averaged `(mean, max)` backbone embeddings for `DeepPLV classify`.
    pub fn extract_rc_embeddings(
        &self,
        sequences: &[&[u8]],
        threads: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        if sequences.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let n = sequences.len();
        let d = self.meta.hidden_dim;
        let mut combined = Vec::with_capacity(2 * n);
        for s in sequences {
            combined.push(encode_dna(s, false));
        }
        for s in sequences {
            combined.push(encode_dna(s, true));
        }
        let out = self.forward_encoded(&combined, threads)?;
        let mut means = Vec::with_capacity(n);
        let mut maxima = Vec::with_capacity(n);
        for i in 0..n {
            let mut mv = vec![0.0f32; d];
            let mut xv = vec![0.0f32; d];
            for j in 0..d {
                mv[j] = 0.5 * (out.mean[i][j] + out.mean[n + i][j]);
                xv[j] = 0.5 * (out.max[i][j] + out.max[n + i][j]);
            }
            means.push(mv);
            maxima.push(xv);
        }
        Ok((means, maxima))
    }
}

#[inline]
pub fn softmax4(logits: &[f32; 4]) -> [f32; 4] {
    let max_v = logits[0].max(logits[1]).max(logits[2]).max(logits[3]);
    let e0 = (logits[0] - max_v).exp();
    let e1 = (logits[1] - max_v).exp();
    let e2 = (logits[2] - max_v).exp();
    let e3 = (logits[3] - max_v).exp();
    let inv = 1.0 / (e0 + e1 + e2 + e3);
    [e0 * inv, e1 * inv, e2 * inv, e3 * inv]
}
