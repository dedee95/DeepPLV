//! Hardware device auto-detection and optional Candle GPU backend (CUDA / Metal).

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Auto,
    Cpu,
    Cuda(usize),
    Metal(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveDevice {
    Cpu,
    Cuda(usize),
    Metal(usize),
}

impl fmt::Display for ActiveDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ActiveDevice::Cpu => write!(f, "cpu"),
            ActiveDevice::Cuda(idx) => write!(f, "cuda:{idx}"),
            ActiveDevice::Metal(idx) => write!(f, "metal:{idx}"),
        }
    }
}

/// Auto-select the best execution device available in this build and host environment.
pub fn resolve_device(pref: DevicePreference) -> Result<ActiveDevice, String> {
    match pref {
        DevicePreference::Cpu => Ok(ActiveDevice::Cpu),
        DevicePreference::Cuda(idx) => {
            #[cfg(feature = "cuda")]
            {
                candle_core::Device::new_cuda(idx)
                    .map(|_| ActiveDevice::Cuda(idx))
                    .map_err(|e| format!("Requested CUDA GPU {idx} is unavailable: {e}"))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = idx;
                Err("CUDA GPU requested, but this DeepPLV binary was built without --features cuda".into())
            }
        }
        DevicePreference::Metal(idx) => {
            #[cfg(feature = "metal")]
            {
                candle_core::Device::new_metal(idx)
                    .map(|_| ActiveDevice::Metal(idx))
                    .map_err(|e| format!("Requested Metal GPU {idx} is unavailable: {e}"))
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = idx;
                Err("Metal GPU requested, but this DeepPLV binary was built without --features metal".into())
            }
        }
        DevicePreference::Auto => {
            #[cfg(feature = "cuda")]
            {
                if candle_core::Device::new_cuda(0).is_ok() {
                    return Ok(ActiveDevice::Cuda(0));
                }
            }
            #[cfg(feature = "metal")]
            {
                if candle_core::Device::new_metal(0).is_ok() {
                    return Ok(ActiveDevice::Metal(0));
                }
            }
            Ok(ActiveDevice::Cpu)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod candle_backend {
    use super::ActiveDevice;
    use crate::safetensors::SafeTensors;
    use candle_core::{DType, Device, Module, Tensor};
    use candle_nn::{Conv1d, Conv1dConfig, LayerNorm, Linear};
    use std::path::Path;

    struct CandleLayerNorm {
        weight: Tensor,
        bias: Tensor,
    }

    impl CandleLayerNorm {
        fn load(st: &SafeTensors, prefix: &str, dev: &Device) -> Result<Self, String> {
            let (_, w) = st.tensor_f32(&format!("{prefix}.weight"))?;
            let (_, b) = st.tensor_f32(&format!("{prefix}.bias"))?;
            let w_len = w.len();
            let weight = Tensor::from_vec(w, (w_len,), dev).map_err(|e| e.to_string())?;
            let bias = Tensor::from_vec(b, (w_len,), dev).map_err(|e| e.to_string())?;
            Ok(Self { weight, bias })
        }

        fn forward_last_dim(&self, x: &Tensor) -> Result<Tensor, String> {
            let ln = LayerNorm::new(self.weight.clone(), self.bias.clone(), 1e-5);
            ln.forward(x).map_err(|e| e.to_string())
        }

        fn forward_ncl(&self, x: &Tensor) -> Result<Tensor, String> {
            let xt = x.transpose(1, 2).map_err(|e| e.to_string())?.contiguous().map_err(|e| e.to_string())?;
            let y = self.forward_last_dim(&xt)?;
            y.transpose(1, 2).map_err(|e| e.to_string())?.contiguous().map_err(|e| e.to_string())
        }
    }

    fn load_conv1d(st: &SafeTensors, name: &str, stride: usize, padding: usize, dev: &Device) -> Result<Conv1d, String> {
        let (shape, data) = st.tensor_f32(name)?;
        if shape.len() != 3 {
            return Err(format!("Expected 3D conv weight for {name}, got {shape:?}"));
        }
        let w = Tensor::from_vec(data, (shape[0], shape[1], shape[2]), dev).map_err(|e| e.to_string())?;
        Ok(Conv1d::new(
            w,
            None,
            Conv1dConfig {
                padding,
                stride,
                dilation: 1,
                groups: 1,
                cudnn_fwd_algo: None,
            },
        ))
    }

    fn load_linear(st: &SafeTensors, prefix: &str, dev: &Device) -> Result<Linear, String> {
        let (wshape, wdata) = st.tensor_f32(&format!("{prefix}.weight"))?;
        let (bshape, bdata) = st.tensor_f32(&format!("{prefix}.bias"))?;
        let w = Tensor::from_vec(wdata, (wshape[0], wshape[1]), dev).map_err(|e| e.to_string())?;
        let b = Tensor::from_vec(bdata, (bshape[0],), dev).map_err(|e| e.to_string())?;
        Ok(Linear::new(w, Some(b)))
    }

    struct ResConv {
        conv1: Conv1d,
        norm1: CandleLayerNorm,
        conv2: Conv1d,
        norm2: CandleLayerNorm,
        skip: Option<Conv1d>,
    }

    impl ResConv {
        fn load(st: &SafeTensors, prefix: &str, stride: usize, has_skip: bool, dev: &Device) -> Result<Self, String> {
            Ok(Self {
                conv1: load_conv1d(st, &format!("{prefix}.conv1.weight"), stride, 3, dev)?,
                norm1: CandleLayerNorm::load(st, &format!("{prefix}.norm1.norm"), dev)?,
                conv2: load_conv1d(st, &format!("{prefix}.conv2.weight"), 1, 2, dev)?,
                norm2: CandleLayerNorm::load(st, &format!("{prefix}.norm2.norm"), dev)?,
                skip: if has_skip {
                    Some(load_conv1d(st, &format!("{prefix}.skip.weight"), stride, 0, dev)?)
                } else {
                    None
                },
            })
        }

        fn forward(&self, x: &Tensor, valid_mask: &Tensor) -> Result<Tensor, String> {
            let z = self.conv1.forward(x).map_err(|e| e.to_string())?;
            let z = self.norm1.forward_ncl(&z)?;
            let z = z.gelu_erf().map_err(|e| e.to_string())?;
            let z = z.broadcast_mul(valid_mask).map_err(|e| e.to_string())?;
            let z = self.conv2.forward(&z).map_err(|e| e.to_string())?;
            let z = self.norm2.forward_ncl(&z)?;
            let skip = match &self.skip {
                Some(s) => s.forward(x).map_err(|e| e.to_string())?,
                None => x.clone(),
            };
            let out = (z + skip).map_err(|e| e.to_string())?.gelu_erf().map_err(|e| e.to_string())?;
            out.broadcast_mul(valid_mask).map_err(|e| e.to_string())
        }
    }

    struct LstmDir {
        w_ih_t: Tensor,
        w_hh_t: Tensor,
        bias: Tensor,
    }

    impl LstmDir {
        fn load(st: &SafeTensors, layer: usize, rev: bool, dev: &Device) -> Result<Self, String> {
            let suf = if rev { "_reverse" } else { "" };
            let (s_ih, w_ih) = st.tensor_f32(&format!("context.rnn.weight_ih_l{layer}{suf}"))?;
            let (s_hh, w_hh) = st.tensor_f32(&format!("context.rnn.weight_hh_l{layer}{suf}"))?;
            let (_, b_ih) = st.tensor_f32(&format!("context.rnn.bias_ih_l{layer}{suf}"))?;
            let (_, b_hh) = st.tensor_f32(&format!("context.rnn.bias_hh_l{layer}{suf}"))?;
            let bias_sum: Vec<f32> = b_ih.iter().zip(&b_hh).map(|(a, b)| a + b).collect();
            let w_ih_t = Tensor::from_vec(w_ih, (s_ih[0], s_ih[1]), dev)
                .map_err(|e| e.to_string())?
                .t()
                .map_err(|e| e.to_string())?
                .contiguous()
                .map_err(|e| e.to_string())?;
            let w_hh_t = Tensor::from_vec(w_hh, (s_hh[0], s_hh[1]), dev)
                .map_err(|e| e.to_string())?
                .t()
                .map_err(|e| e.to_string())?
                .contiguous()
                .map_err(|e| e.to_string())?;
            let bias = Tensor::from_vec(bias_sum, (s_ih[0],), dev).map_err(|e| e.to_string())?;
            Ok(Self { w_ih_t, w_hh_t, bias })
        }

        fn run(&self, x: &Tensor, hidden_size: usize, reverse: bool, dev: &Device) -> Result<Tensor, String> {
            let (b, t, dim) = x.dims3().map_err(|e| e.to_string())?;
            let x2 = x.reshape((b * t, dim)).map_err(|e| e.to_string())?;
            let gx = x2
                .matmul(&self.w_ih_t)
                .map_err(|e| e.to_string())?
                .broadcast_add(&self.bias)
                .map_err(|e| e.to_string())?
                .reshape((b, t, 4 * hidden_size))
                .map_err(|e| e.to_string())?;
            let mut h = Tensor::zeros((b, hidden_size), DType::F32, dev).map_err(|e| e.to_string())?;
            let mut c = Tensor::zeros((b, hidden_size), DType::F32, dev).map_err(|e| e.to_string())?;
            let mut outputs = vec![h.clone(); t];
            let range: Vec<usize> = if reverse { (0..t).rev().collect() } else { (0..t).collect() };
            for step in range {
                let gx_t = gx.narrow(1, step, 1).map_err(|e| e.to_string())?.squeeze(1).map_err(|e| e.to_string())?;
                let gh = h.matmul(&self.w_hh_t).map_err(|e| e.to_string())?;
                let gates = (gx_t + gh).map_err(|e| e.to_string())?;
                let i = candle_nn::ops::sigmoid(&gates.narrow(1, 0, hidden_size).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                let f = candle_nn::ops::sigmoid(&gates.narrow(1, hidden_size, hidden_size).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                let g = gates
                    .narrow(1, 2 * hidden_size, hidden_size)
                    .map_err(|e| e.to_string())?
                    .tanh()
                    .map_err(|e| e.to_string())?;
                let o = candle_nn::ops::sigmoid(&gates.narrow(1, 3 * hidden_size, hidden_size).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                c = ((f * c).map_err(|e| e.to_string())? + (i * g).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                h = (o * c.tanh().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
                outputs[step] = h.clone();
            }
            Tensor::stack(&outputs, 1).map_err(|e| e.to_string())
        }
    }

    pub struct CandleModel {
        dev: Device,
        hidden_dim: usize,
        stem_conv: Conv1d,
        stem_norm: CandleLayerNorm,
        same: ResConv,
        down16: ResConv,
        down64: ResConv,
        down128: ResConv,
        lstm_layers: Vec<(LstmDir, LstmDir)>,
        context_norm: CandleLayerNorm,
        final_norm: CandleLayerNorm,
        head_fc1: Linear,
        head_fc2: Linear,
    }

    impl CandleModel {
        pub fn load(path: &Path, active: ActiveDevice, hidden_dim: usize, layers: usize) -> Result<Self, String> {
            let dev = match active {
                #[cfg(feature = "cuda")]
                ActiveDevice::Cuda(idx) => Device::new_cuda(idx).map_err(|e| e.to_string())?,
                #[cfg(feature = "metal")]
                ActiveDevice::Metal(idx) => Device::new_metal(idx).map_err(|e| e.to_string())?,
                _ => return Err("CandleModel requires a GPU device".into()),
            };
            let st = SafeTensors::load(path)?;
            let mut lstm_layers = Vec::with_capacity(layers);
            for l in 0..layers {
                lstm_layers.push((
                    LstmDir::load(&st, l, false, &dev)?,
                    LstmDir::load(&st, l, true, &dev)?,
                ));
            }
            Ok(Self {
                stem_conv: load_conv1d(&st, "stem.conv.weight", 4, 7, &dev)?,
                stem_norm: CandleLayerNorm::load(&st, "stem.norm.norm", &dev)?,
                same: ResConv::load(&st, "stem.same", 1, false, &dev)?,
                down16: ResConv::load(&st, "stem.down16", 4, true, &dev)?,
                down64: ResConv::load(&st, "stem.down64", 4, true, &dev)?,
                down128: ResConv::load(&st, "stem.down128", 2, true, &dev)?,
                lstm_layers,
                context_norm: CandleLayerNorm::load(&st, "context.norm", &dev)?,
                final_norm: CandleLayerNorm::load(&st, "norm", &dev)?,
                head_fc1: load_linear(&st, "head.classifier.0", &dev)?,
                head_fc2: load_linear(&st, "head.classifier.3", &dev)?,
                dev,
                hidden_dim,
            })
        }

        fn make_valid_mask(&self, lengths: &[usize], width: usize, stride: usize) -> Result<Tensor, String> {
            let b = lengths.len();
            let mut data = vec![0.0f32; b * width];
            for (bi, &len) in lengths.iter().enumerate() {
                let valid = len.div_ceil(stride).min(width);
                for pos in 0..valid {
                    data[bi * width + pos] = 1.0;
                }
            }
            Tensor::from_vec(data, (b, 1, width), &self.dev).map_err(|e| e.to_string())
        }

        pub fn forward_equal_len_batch(
            &self,
            encoded: &[Vec<u8>],
        ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<[f32; 4]>), String> {
            let b = encoded.len();
            let seq_len = encoded[0].len();
            let width = seq_len.div_ceil(128) * 128;
            let mut onehot = vec![0.0f32; b * 6 * width];
            for (bi, seq) in encoded.iter().enumerate() {
                let base = bi * 6 * width;
                for (pos, &tok) in seq.iter().enumerate() {
                    if tok < 6 {
                        onehot[base + (tok as usize) * width + pos] = 1.0;
                    }
                }
            }
            let lengths = vec![seq_len; b];
            let x = Tensor::from_vec(onehot, (b, 6, width), &self.dev).map_err(|e| e.to_string())?;
            let x = self.stem_conv.forward(&x).map_err(|e| e.to_string())?;
            let x = self.stem_norm.forward_ncl(&x)?;
            let x = x.gelu_erf().map_err(|e| e.to_string())?;
            let m4 = self.make_valid_mask(&lengths, width / 4, 4)?;
            let x = x.broadcast_mul(&m4).map_err(|e| e.to_string())?;
            let x = self.same.forward(&x, &m4)?;
            let m16 = self.make_valid_mask(&lengths, width / 16, 16)?;
            let x = self.down16.forward(&x, &m16)?;
            let m64 = self.make_valid_mask(&lengths, width / 64, 64)?;
            let x = self.down64.forward(&x, &m64)?;
            let m128 = self.make_valid_mask(&lengths, width / 128, 128)?;
            let x = self.down128.forward(&x, &m128)?;

            let tokens = x.transpose(1, 2).map_err(|e| e.to_string())?.contiguous().map_err(|e| e.to_string())?;
            let mut cur = tokens.clone();
            let h_half = self.hidden_dim / 2;
            for (fwd, rev) in &self.lstm_layers {
                let hf = fwd.run(&cur, h_half, false, &self.dev)?;
                let hr = rev.run(&cur, h_half, true, &self.dev)?;
                cur = Tensor::cat(&[hf, hr], 2).map_err(|e| e.to_string())?;
            }
            let cur = self.context_norm.forward_last_dim(&(cur + tokens).map_err(|e| e.to_string())?)?;
            let cur = self.final_norm.forward_last_dim(&cur)?;

            let mean = cur.mean(1).map_err(|e| e.to_string())?;
            let maximum = cur.max(1).map_err(|e| e.to_string())?;
            let feat = Tensor::cat(&[&mean, &maximum], 1).map_err(|e| e.to_string())?;
            let h = self.head_fc1.forward(&feat).map_err(|e| e.to_string())?.gelu_erf().map_err(|e| e.to_string())?;
            let logits = self.head_fc2.forward(&h).map_err(|e| e.to_string())?;

            let mean_v = mean.to_vec2::<f32>().map_err(|e| e.to_string())?;
            let max_v = maximum.to_vec2::<f32>().map_err(|e| e.to_string())?;
            let log_v = logits.to_vec2::<f32>().map_err(|e| e.to_string())?;
            let mut out_logits = Vec::with_capacity(b);
            for row in log_v {
                out_logits.push([row[0], row[1], row[2], row[3]]);
            }
            Ok((mean_v, max_v, out_logits))
        }
    }
}
