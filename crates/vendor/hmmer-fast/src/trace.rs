//! P7_TRACE: state paths (the subset of p7_trace.c the post-filter stack needs).

pub const T_BOGUS: u8 = 0;
pub const T_M: u8 = 1;
pub const T_D: u8 = 2;
pub const T_I: u8 = 3;
pub const T_S: u8 = 4;
pub const T_N: u8 = 5;
pub const T_B: u8 = 6;
pub const T_E: u8 = 7;
pub const T_C: u8 = 8;
pub const T_T: u8 = 9;
pub const T_J: u8 = 10;
pub const T_X: u8 = 11;

#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub st: Vec<u8>,
    pub k: Vec<i32>,
    pub i: Vec<i32>,
    pub pp: Vec<f32>,
    pub m: usize,
    pub l: usize,
    pub ndom: usize,
    pub tfrom: Vec<usize>,
    pub tto: Vec<usize>,
    pub sqfrom: Vec<i32>,
    pub sqto: Vec<i32>,
    pub hmmfrom: Vec<i32>,
    pub hmmto: Vec<i32>,
}

impl Trace {
    #[inline]
    pub fn n(&self) -> usize {
        self.st.len()
    }

    /// p7_trace_Reuse()
    pub fn reuse(&mut self) {
        self.st.clear();
        self.k.clear();
        self.i.clear();
        self.pp.clear();
        self.m = 0;
        self.l = 0;
        self.ndom = 0;
        self.tfrom.clear();
        self.tto.clear();
        self.sqfrom.clear();
        self.sqto.clear();
        self.hmmfrom.clear();
        self.hmmto.clear();
    }

    /// p7_trace_AppendWithPP(); p7_trace_Append() is the same with pp ignored (stored as 0).
    #[inline]
    pub fn append(&mut self, st: u8, k: i32, i: i32, pp: f32) {
        let (ii, kk, p) = match st {
            T_N | T_C | T_J => {
                let prev = *self.st.last().expect("N/C/J appended to empty trace");
                if prev == st {
                    (i, 0, pp)
                } else {
                    (0, 0, 0.0)
                }
            }
            T_X | T_S | T_B | T_E | T_T => (0, 0, 0.0),
            T_D => (0, k, 0.0),
            T_M | T_I => (i, k, pp),
            _ => panic!("no such state {st}; can't append"),
        };
        self.st.push(st);
        self.k.push(kk);
        self.i.push(ii);
        self.pp.push(p);
    }

    /// p7_trace_Reverse()
    pub fn reverse(&mut self) {
        let n = self.n();
        for z in 0..n {
            let s = self.st[z];
            if (s == T_N || s == T_C || s == T_J) && z + 1 < n && self.st[z + 1] == s && self.i[z] == 0 && self.i[z + 1] > 0 {
                self.i[z] = self.i[z + 1];
                self.i[z + 1] = 0;
                self.pp[z] = self.pp[z + 1];
                self.pp[z + 1] = 0.0;
            }
        }
        self.st.reverse();
        self.k.reverse();
        self.i.reverse();
        self.pp.reverse();
    }

    /// p7_trace_Index()
    pub fn index(&mut self) {
        self.ndom = 0;
        self.tfrom.clear();
        self.tto.clear();
        self.sqfrom.clear();
        self.sqto.clear();
        self.hmmfrom.clear();
        self.hmmto.clear();
        for z in 0..self.n() {
            match self.st[z] {
                T_B => {
                    self.tfrom.push(z);
                    self.tto.push(0);
                    self.sqfrom.push(0);
                    self.sqto.push(0);
                    self.hmmfrom.push(0);
                    self.hmmto.push(0);
                }
                T_M => {
                    let d = self.ndom;
                    if self.sqfrom[d] == 0 {
                        self.sqfrom[d] = self.i[z];
                    }
                    if self.hmmfrom[d] == 0 {
                        self.hmmfrom[d] = self.k[z];
                    }
                    self.sqto[d] = self.i[z];
                    self.hmmto[d] = self.k[z];
                }
                T_E => {
                    self.tto[self.ndom] = z;
                    self.ndom += 1;
                }
                _ => {}
            }
        }
    }
}
