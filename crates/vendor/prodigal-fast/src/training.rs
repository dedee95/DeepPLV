//! Training parameters (port of training.h/.c) and the 50 metagenomic models.

use std::io::{Read, Write};
use std::sync::OnceLock;

pub const NUM_META: usize = 50;
pub const MOT_LEN: usize = 4 * 4 * 4096;
pub const TRAINING_BYTES: usize = 558_392;

include!(concat!(env!("OUT_DIR"), "/meta_desc.rs"));
static META_BLOB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/meta_models.bin"));

#[derive(Clone)]
pub struct Training {
    pub gc: f64,
    pub trans_table: i32,
    pub st_wt: f64,
    pub bias: [f64; 3],
    pub type_wt: [f64; 3],
    pub uses_sd: i32,
    pub rbs_wt: [f64; 28],
    pub ups_comp: [[f64; 4]; 32],
    /// mot_wt[len-3][spacendx][motif] flattened as ((i*4)+j)*4096+k
    pub mot_wt: Vec<f64>,
    pub no_mot: f64,
    pub gene_dc: Vec<f64>,
}

impl Default for Training {
    fn default() -> Self {
        Training {
            gc: 0.0,
            trans_table: 0,
            st_wt: 0.0,
            bias: [0.0; 3],
            type_wt: [0.0; 3],
            uses_sd: 0,
            rbs_wt: [0.0; 28],
            ups_comp: [[0.0; 4]; 32],
            mot_wt: vec![0.0; MOT_LEN],
            no_mot: 0.0,
            gene_dc: vec![0.0; 4096],
        }
    }
}

#[inline(always)]
pub fn mot_idx(i: usize, j: usize, k: usize) -> usize {
    ((i * 4) + j) * 4096 + k
}

impl Training {
    /// Serialize exactly as `fwrite(tinf, sizeof(struct _training), 1, fh)` on x86-64.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(TRAINING_BYTES);
        let f = |b: &mut Vec<u8>, x: f64| b.extend_from_slice(&x.to_le_bytes());
        f(&mut b, self.gc);
        b.extend_from_slice(&self.trans_table.to_le_bytes());
        b.extend_from_slice(&[0u8; 4]);
        f(&mut b, self.st_wt);
        for x in self.bias { f(&mut b, x); }
        for x in self.type_wt { f(&mut b, x); }
        b.extend_from_slice(&self.uses_sd.to_le_bytes());
        b.extend_from_slice(&[0u8; 4]);
        for x in self.rbs_wt { f(&mut b, x); }
        for r in self.ups_comp { for x in r { f(&mut b, x); } }
        for &x in &self.mot_wt { f(&mut b, x); }
        f(&mut b, self.no_mot);
        for &x in &self.gene_dc { f(&mut b, x); }
        debug_assert_eq!(b.len(), TRAINING_BYTES);
        b
    }

    pub fn from_bytes(b: &[u8]) -> Training {
        let mut t = Training::default();
        t.gc = f64::from_le_bytes(b[0..8].try_into().unwrap());
        t.trans_table = i32::from_le_bytes(b[8..12].try_into().unwrap());
        let mut p = 16usize;
        let rf = |p: &mut usize| {
            let v = f64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        };
        t.st_wt = rf(&mut p);
        for i in 0..3 { t.bias[i] = rf(&mut p); }
        for i in 0..3 { t.type_wt[i] = rf(&mut p); }
        t.uses_sd = i32::from_le_bytes(b[72..76].try_into().unwrap());
        p = 80;
        for i in 0..28 { t.rbs_wt[i] = rf(&mut p); }
        for i in 0..32 { for j in 0..4 { t.ups_comp[i][j] = rf(&mut p); } }
        for i in 0..MOT_LEN { t.mot_wt[i] = rf(&mut p); }
        t.no_mot = rf(&mut p);
        for i in 0..4096 { t.gene_dc[i] = rf(&mut p); }
        t
    }
}

/// read_training_file: 0 ok, 1 cannot open, -1 short read.
pub fn read_training_file(path: &str) -> (i32, Option<Training>) {
    let mut fh = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return (1, None),
    };
    let mut buf = vec![0u8; TRAINING_BYTES];
    let mut got = 0usize;
    while got < TRAINING_BYTES {
        match fh.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => break,
        }
    }
    if got != TRAINING_BYTES {
        // fread copies the partial record into the struct before failing
        let mut full = vec![0u8; TRAINING_BYTES];
        full[..got].copy_from_slice(&buf[..got]);
        return (-1, Some(Training::from_bytes(&full)));
    }
    (0, Some(Training::from_bytes(&buf)))
}

pub fn write_training_file(path: &str, t: &Training) -> i32 {
    match std::fs::File::create(path) {
        Ok(mut f) => {
            if f.write_all(&t.to_bytes()).is_err() {
                return -1;
            }
            0
        }
        Err(_) => -1,
    }
}

pub struct MetaBin {
    pub desc: String,
    pub tinf: Training,
}

fn load_meta() -> Vec<MetaBin> {
    let vals: Vec<i16> = META_BLOB.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let per = 1 + 1 + 1 + 3 + 3 + 1 + 28 + 128 + MOT_LEN + 1 + 4096;
    assert_eq!(vals.len(), per * NUM_META);
    let mut out = Vec::with_capacity(NUM_META);
    for m in 0..NUM_META {
        let v = &vals[m * per..(m + 1) * per];
        let d = |x: i16| (x as f64) / 1000.0;
        let iv = |x: i16| (x as i32) / 1000;
        let mut t = Training::default();
        let mut p = 0usize;
        t.gc = d(v[p]); p += 1;
        t.trans_table = iv(v[p]); p += 1;
        t.st_wt = d(v[p]); p += 1;
        for i in 0..3 { t.bias[i] = d(v[p]); p += 1; }
        for i in 0..3 { t.type_wt[i] = d(v[p]); p += 1; }
        t.uses_sd = iv(v[p]); p += 1;
        for i in 0..28 { t.rbs_wt[i] = d(v[p]); p += 1; }
        for i in 0..32 { for j in 0..4 { t.ups_comp[i][j] = d(v[p]); p += 1; } }
        for i in 0..MOT_LEN { t.mot_wt[i] = d(v[p]); p += 1; }
        t.no_mot = d(v[p]); p += 1;
        for i in 0..4096 { t.gene_dc[i] = d(v[p]); p += 1; }
        debug_assert_eq!(p, per);
        let (name, dom, gcp) = META_DESC[m];
        let desc = format!(
            "{}|{}|{}|{}|{}|{}",
            m,
            name,
            dom,
            crate::cfmt::f(1, gcp),
            t.trans_table,
            t.uses_sd
        );
        out.push(MetaBin { desc, tinf: t });
    }
    out
}

static META: OnceLock<Vec<MetaBin>> = OnceLock::new();

pub fn meta_bins() -> &'static [MetaBin] {
    META.get_or_init(load_meta)
}
