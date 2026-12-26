//! p7_alidisplay_Create(): build the alignment display of one domain from an OA trace.

use crate::alphabet::{SEQ_INMAP, SYM};
use crate::fwdback::FbProfile;
use crate::profile::Profile;
use crate::trace::*;
use crate::types::AliDisplay;

/// Sequence identity needed for the display (ESL_SQ fields).
pub struct SeqInfo<'a> {
    pub name: &'a str,
    pub acc: Option<&'a str>,
    pub desc: Option<&'a str>,
    /// 1-indexed digital sequence with sentinels
    pub dsq: &'a [u8],
    pub l: usize,
}

/// p7_alidisplay_EncodePostProb()
#[inline]
pub fn encode_post_prob(p: f32) -> u8 {
    let v = p as f64 + 0.05;
    if v >= 1.0 {
        b'*'
    } else {
        ((v * 10.0) as i32 as u8).wrapping_add(b'0')
    }
}

/// p7_alidisplay_Create(tr, which=0, om, sq) for an un-indexed trace (as domain definition uses).
pub fn alidisplay_create(tr: &Trace, om: &FbProfile, gm: &Profile, sq: &SeqInfo) -> AliDisplay {
    let n = tr.n();
    assert!(tr.ndom == 0, "alidisplay_create expects an un-indexed trace");
    // find the first B, then the next M
    let mut which: i32 = 0;
    let mut z1 = 0usize;
    while which >= 0 && z1 < n {
        if tr.st[z1] == T_B {
            which -= 1;
        }
        z1 += 1;
    }
    assert!(z1 < n, "alidisplay: no such domain in trace");
    while z1 < n && tr.st[z1] != T_M {
        z1 += 1;
    }
    assert!(z1 < n, "alidisplay: no M state in trace (corrupt trace)");
    let mut z2 = z1;
    while z2 < n && tr.st[z2] != T_E {
        z2 += 1;
    }
    let mut z2i = z2 as isize;
    while z2i >= 0 && tr.st[z2i as usize] != T_M {
        z2i -= 1;
    }
    assert!(z2i >= 0, "alidisplay: no M state in trace (corrupt trace)");
    let z2 = z2i as usize;
    let len = z2 - z1 + 1;

    let line_from = |src: &Vec<u8>| -> String {
        let mut s = Vec::with_capacity(len);
        for z in z1..=z2 {
            s.push(if tr.st[z] == T_I { b'.' } else { src[tr.k[z] as usize] });
        }
        String::from_utf8(s).expect("non-UTF8 annotation line")
    };
    let rfline = gm.rf.as_ref().map(line_from);
    let csline = gm.cs.as_ref().map(line_from);

    let mut pp = Vec::with_capacity(len);
    for z in z1..=z2 {
        pp.push(if tr.st[z] == T_D { b'.' } else { encode_post_prob(tr.pp[z]) });
    }

    let mut model = Vec::with_capacity(len);
    let mut mline = Vec::with_capacity(len);
    let mut aseq = Vec::with_capacity(len);
    for z in z1..=z2 {
        let k = tr.k[z] as usize;
        let i = tr.i[z] as usize;
        let x = sq.dsq[i];
        match tr.st[z] {
            T_M => {
                let c = gm.consensus[k];
                model.push(c);
                if x == SEQ_INMAP[c as usize] {
                    mline.push(c);
                } else if om.emission(k, x as usize) > 1.0 {
                    mline.push(b'+');
                } else {
                    mline.push(b' ');
                }
                aseq.push(SYM[x as usize].to_ascii_uppercase());
            }
            T_I => {
                model.push(b'.');
                mline.push(b' ');
                aseq.push(SYM[x as usize].to_ascii_lowercase());
            }
            T_D => {
                model.push(gm.consensus[k]);
                mline.push(b' ');
                aseq.push(b'-');
            }
            s => panic!("invalid state {s} in trace: not M,D,I"),
        }
    }
    // shrink: the lines grew by push (capacity up to 2x), and hits are held until output
    let tos = |mut v: Vec<u8>| {
        v.shrink_to_fit();
        String::from_utf8(v).expect("non-UTF8 alignment line")
    };
    AliDisplay {
        rfline,
        mmline: None,
        csline,
        model: tos(model),
        mline: tos(mline),
        aseq: tos(aseq),
        ppline: Some(tos(pp)),
        n: len,
        hmmname: gm.name.clone(),
        hmmacc: gm.acc.clone().unwrap_or_default(),
        hmmfrom: tr.k[z1],
        hmmto: tr.k[z2],
        m: gm.m as i32,
        sqname: sq.name.to_string(),
        sqacc: sq.acc.unwrap_or("").to_string(),
        sqfrom: tr.i[z1] as i64,
        sqto: tr.i[z2] as i64,
        l: sq.l as i64,
    }
}
