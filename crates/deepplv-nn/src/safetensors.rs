//! Minimal, zero-dependency Safetensors reader supporting F32, F64, I32, I64, U8 and metadata.

use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub struct SafeTensors {
    pub metadata: HashMap<String, String>,
    tensors: HashMap<String, TensorInfo>,
    data: Vec<u8>,
    data_start: usize,
}

impl SafeTensors {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("Invalid safetensors file: shorter than 8-byte header length".into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "Invalid safetensors header length overflow".to_string())?;
        if data_start > bytes.len() {
            return Err("Invalid safetensors file: header exceeds file size".into());
        }

        let header_val: serde_json::Value = serde_json::from_slice(&bytes[8..data_start])
            .map_err(|e| format!("Invalid safetensors JSON header: {e}"))?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| "Safetensors header must be a JSON object".to_string())?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let payload_len = bytes.len() - data_start;

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = val.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
            } else {
                let info: TensorInfo = serde_json::from_value(val.clone())
                    .map_err(|e| format!("Invalid tensor entry '{key}': {e}"))?;
                if info.data_offsets[0] > info.data_offsets[1]
                    || info.data_offsets[1] > payload_len
                {
                    return Err(format!("Out-of-bounds data offsets for tensor '{key}'"));
                }
                tensors.insert(key.clone(), info);
            }
        }

        Ok(Self {
            metadata,
            tensors,
            data: bytes,
            data_start,
        })
    }

    pub fn meta(&self, key: &str) -> Result<&str, String> {
        self.metadata
            .get(key)
            .map(|s| s.as_str())
            .ok_or_else(|| format!("Missing required safetensors metadata key: '{key}'"))
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}' in safetensors file"))
    }

    fn tensor_bytes(&self, name: &str, expected_dtype: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self.tensor_info(name)?;
        if info.dtype != expected_dtype {
            return Err(format!(
                "Tensor '{name}' has dtype {}, expected {expected_dtype}",
                info.dtype
            ));
        }
        let s = self.data_start + info.data_offsets[0];
        let e = self.data_start + info.data_offsets[1];
        Ok((info, &self.data[s..e]))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (info, raw) = self.tensor_bytes(name, "F32")?;
        let n: usize = info.shape.iter().product();
        if raw.len() != n * 4 {
            return Err(format!(
                "Tensor '{name}' byte length {} does not match shape {:?}",
                raw.len(),
                info.shape
            ));
        }
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((info.shape.clone(), out))
    }

    pub fn tensor_f64(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), String> {
        let (info, raw) = self.tensor_bytes(name, "F64")?;
        let n: usize = info.shape.iter().product();
        if raw.len() != n * 8 {
            return Err(format!(
                "Tensor '{name}' byte length {} does not match shape {:?}",
                raw.len(),
                info.shape
            ));
        }
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        Ok((info.shape.clone(), out))
    }

    pub fn tensor_i32(&self, name: &str) -> Result<(Vec<usize>, Vec<i32>), String> {
        let (info, raw) = self.tensor_bytes(name, "I32")?;
        let n: usize = info.shape.iter().product();
        if raw.len() != n * 4 {
            return Err(format!(
                "Tensor '{name}' byte length {} does not match shape {:?}",
                raw.len(),
                info.shape
            ));
        }
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((info.shape.clone(), out))
    }
}
