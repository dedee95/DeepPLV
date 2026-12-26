//! Port of the CDeflineGenerator path BLAST formatters take for protein sequences that carry
//! only Seq-ids and a title (objmgr/util/create_defline.cpp), with NStr::HtmlDecode.

use crate::db::{SeqId, TextKind};

/// s_tpaPrefixList (create_defline.cpp).
const TPA_PREFIXES: [&str; 10] = [
    "TPA:",
    "TPA_exp:",
    "TPA_inf:",
    "TPA_reasm:",
    "TPA_asm:",
    "TSA:",
    "UNVERIFIED_ORG:",
    "UNVERIFIED_ASMBLY:",
    "UNVERIFIED_CONTAM:",
    "UNVERIFIED:",
];

/// s_HtmlEntities (corelib/ncbistr.cpp).
const HTML_ENTITIES: [(u32, &str); 280] = [
    (9, "Tab"),
    (10, "NewLine"),
    (33, "excl"),
    (34, "quot"),
    (35, "num"),
    (36, "dollar"),
    (37, "percnt"),
    (38, "amp"),
    (39, "apos"),
    (40, "lpar"),
    (41, "rpar"),
    (42, "ast"),
    (43, "plus"),
    (44, "comma"),
    (46, "period"),
    (47, "sol"),
    (58, "colon"),
    (59, "semi"),
    (60, "lt"),
    (61, "equals"),
    (62, "gt"),
    (63, "quest"),
    (64, "commat"),
    (91, "lsqb"),
    (92, "bsol"),
    (93, "rsqb"),
    (94, "Hat"),
    (95, "lowbar"),
    (96, "grave"),
    (123, "lcub"),
    (124, "verbar"),
    (125, "rcub"),
    (160, "nbsp"),
    (161, "iexcl"),
    (162, "cent"),
    (163, "pound"),
    (164, "curren"),
    (165, "yen"),
    (166, "brvbar"),
    (167, "sect"),
    (168, "uml"),
    (169, "copy"),
    (170, "ordf"),
    (171, "laquo"),
    (172, "not"),
    (173, "shy"),
    (174, "reg"),
    (175, "macr"),
    (176, "deg"),
    (177, "plusmn"),
    (178, "sup2"),
    (179, "sup3"),
    (180, "acute"),
    (181, "micro"),
    (182, "para"),
    (183, "middot"),
    (184, "cedil"),
    (185, "sup1"),
    (186, "ordm"),
    (187, "raquo"),
    (188, "frac14"),
    (189, "frac12"),
    (190, "frac34"),
    (191, "iquest"),
    (192, "Agrave"),
    (193, "Aacute"),
    (194, "Acirc"),
    (195, "Atilde"),
    (196, "Auml"),
    (197, "Aring"),
    (198, "AElig"),
    (199, "Ccedil"),
    (200, "Egrave"),
    (201, "Eacute"),
    (202, "Ecirc"),
    (203, "Euml"),
    (204, "Igrave"),
    (205, "Iacute"),
    (206, "Icirc"),
    (207, "Iuml"),
    (208, "ETH"),
    (209, "Ntilde"),
    (210, "Ograve"),
    (211, "Oacute"),
    (212, "Ocirc"),
    (213, "Otilde"),
    (214, "Ouml"),
    (215, "times"),
    (216, "Oslash"),
    (217, "Ugrave"),
    (218, "Uacute"),
    (219, "Ucirc"),
    (220, "Uuml"),
    (221, "Yacute"),
    (222, "THORN"),
    (223, "szlig"),
    (224, "agrave"),
    (225, "aacute"),
    (226, "acirc"),
    (227, "atilde"),
    (228, "auml"),
    (229, "aring"),
    (230, "aelig"),
    (231, "ccedil"),
    (232, "egrave"),
    (233, "eacute"),
    (234, "ecirc"),
    (235, "euml"),
    (236, "igrave"),
    (237, "iacute"),
    (238, "icirc"),
    (239, "iuml"),
    (240, "eth"),
    (241, "ntilde"),
    (242, "ograve"),
    (243, "oacute"),
    (244, "ocirc"),
    (245, "otilde"),
    (246, "ouml"),
    (247, "divide"),
    (248, "oslash"),
    (249, "ugrave"),
    (250, "uacute"),
    (251, "ucirc"),
    (252, "uuml"),
    (253, "yacute"),
    (254, "thorn"),
    (255, "yuml"),
    (338, "OElig"),
    (339, "oelig"),
    (352, "Scaron"),
    (353, "scaron"),
    (376, "Yuml"),
    (402, "fnof"),
    (710, "circ"),
    (732, "tilde"),
    (913, "Alpha"),
    (914, "Beta"),
    (915, "Gamma"),
    (916, "Delta"),
    (917, "Epsilon"),
    (918, "Zeta"),
    (919, "Eta"),
    (920, "Theta"),
    (921, "Iota"),
    (922, "Kappa"),
    (923, "Lambda"),
    (924, "Mu"),
    (925, "Nu"),
    (926, "Xi"),
    (927, "Omicron"),
    (928, "Pi"),
    (929, "Rho"),
    (931, "Sigma"),
    (932, "Tau"),
    (933, "Upsilon"),
    (934, "Phi"),
    (935, "Chi"),
    (936, "Psi"),
    (937, "Omega"),
    (945, "alpha"),
    (946, "beta"),
    (947, "gamma"),
    (948, "delta"),
    (949, "epsilon"),
    (950, "zeta"),
    (951, "eta"),
    (952, "theta"),
    (953, "iota"),
    (954, "kappa"),
    (955, "lambda"),
    (956, "mu"),
    (957, "nu"),
    (958, "xi"),
    (959, "omicron"),
    (960, "pi"),
    (961, "rho"),
    (962, "sigmaf"),
    (963, "sigma"),
    (964, "tau"),
    (965, "upsilon"),
    (966, "phi"),
    (967, "chi"),
    (968, "psi"),
    (969, "omega"),
    (977, "thetasym"),
    (978, "upsih"),
    (982, "piv"),
    (8194, "ensp"),
    (8195, "emsp"),
    (8201, "thinsp"),
    (8204, "zwnj"),
    (8205, "zwj"),
    (8206, "lrm"),
    (8207, "rlm"),
    (8211, "ndash"),
    (8212, "mdash"),
    (8216, "lsquo"),
    (8217, "rsquo"),
    (8218, "sbquo"),
    (8220, "ldquo"),
    (8221, "rdquo"),
    (8222, "bdquo"),
    (8224, "dagger"),
    (8225, "Dagger"),
    (8226, "bull"),
    (8230, "hellip"),
    (8240, "permil"),
    (8242, "prime"),
    (8243, "Prime"),
    (8249, "lsaquo"),
    (8250, "rsaquo"),
    (8254, "oline"),
    (8260, "frasl"),
    (8364, "euro"),
    (8472, "weierp"),
    (8465, "image"),
    (8476, "real"),
    (8482, "trade"),
    (8501, "alefsym"),
    (8592, "larr"),
    (8593, "uarr"),
    (8594, "rarr"),
    (8595, "darr"),
    (8596, "harr"),
    (8629, "crarr"),
    (8656, "lArr"),
    (8657, "uArr"),
    (8658, "rArr"),
    (8659, "dArr"),
    (8660, "hArr"),
    (8704, "forall"),
    (8706, "part"),
    (8707, "exist"),
    (8709, "empty"),
    (8711, "nabla"),
    (8712, "isin"),
    (8713, "notin"),
    (8715, "ni"),
    (8719, "prod"),
    (8721, "sum"),
    (8722, "minus"),
    (8727, "lowast"),
    (8730, "radic"),
    (8733, "prop"),
    (8734, "infin"),
    (8736, "ang"),
    (8743, "and"),
    (8744, "or"),
    (8745, "cap"),
    (8746, "cup"),
    (8747, "int"),
    (8756, "there4"),
    (8764, "sim"),
    (8773, "cong"),
    (8776, "asymp"),
    (8800, "ne"),
    (8801, "equiv"),
    (8804, "le"),
    (8805, "ge"),
    (8834, "sub"),
    (8835, "sup"),
    (8836, "nsub"),
    (8838, "sube"),
    (8839, "supe"),
    (8853, "oplus"),
    (8855, "otimes"),
    (8869, "perp"),
    (8901, "sdot"),
    (8968, "lceil"),
    (8969, "rceil"),
    (8970, "lfloor"),
    (8971, "rfloor"),
    (9001, "lang"),
    (9002, "rang"),
    (9674, "loz"),
    (9824, "spades"),
    (9827, "clubs"),
    (9829, "hearts"),
    (9830, "diams"),
];

fn rfind_not_of(s: &[u8], set: &[u8]) -> Option<usize> {
    s.iter().rposition(|c| !set.contains(c))
}

/// Port of CDeflineGenerator::GenerateDefline for a protein Bioseq with Seq-ids `ids` and title
/// descriptor `title` (no source, MolInfo or features, as SeqDB and the FASTA reader build them).
pub fn generate_defline(ids: &[SeqId], title: &str) -> Vec<u8> {
    let mut main: Vec<u8> = title.as_bytes().to_vec();
    if let Some(p) = rfind_not_of(&main, b".,;~ ") {
        main.truncate(p + 1);
    }
    let third_party = ids
        .iter()
        .any(|id| matches!(id, SeqId::Text(TextKind::Tpg | TextKind::Tpe | TextKind::Tpd, _)));
    if main.is_empty() {
        let pdb = ids.iter().find_map(|id| match id {
            SeqId::Pdb(p) => Some(p),
            _ => None,
        });
        let patent = ids.iter().find_map(|id| match id {
            SeqId::Patent(p) => Some(p),
            _ => None,
        });
        if let Some(p) = pdb {
            let chain = p.chain.unwrap_or(0);
            if (0x20..0x7f).contains(&chain) {
                main = format!("Chain {}, ", chain as u8 as char).into_bytes();
            }
        } else if let Some(p) = patent {
            main = format!("Sequence {} from Patent {} {}", p.seqid, p.country, p.id).into_bytes();
        }
        if main.is_empty() {
            main = b"unnamed protein product".to_vec();
        }
    }
    for prefix in TPA_PREFIXES {
        if main.len() >= prefix.len() && main[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes()) {
            main.drain(..prefix.len());
        }
    }
    let lead = main.iter().position(|&c| c != b' ').unwrap_or(main.len());
    main.drain(..lead);
    let mut decoded = html_decode(&main);
    if let Some(p) = rfind_not_of(&decoded, b",;~ ") {
        decoded.truncate(p + 1);
    }
    let mut penult: Vec<u8> = Vec::new();
    if third_party {
        penult.extend_from_slice(b"TPA: ");
    }
    penult.extend_from_slice(&decoded);
    clean_and_compress(&penult, true)
}

/// Port of CUtf8::x_AppendChar.
fn append_utf8(out: &mut Vec<u8>, ch: u32) {
    if ch < 0x80 {
        out.push(ch as u8);
    } else if ch < 0x800 {
        out.push(((ch >> 6) | 0xC0) as u8);
        out.push(((ch & 0x3F) | 0x80) as u8);
    } else if ch < 0x10000 {
        out.push(((ch >> 12) | 0xE0) as u8);
        out.push((((ch >> 6) & 0x3F) | 0x80) as u8);
        out.push(((ch & 0x3F) | 0x80) as u8);
    } else {
        out.push(((ch >> 18) | 0xF0) as u8);
        out.push((((ch >> 12) & 0x3F) | 0x80) as u8);
        out.push((((ch >> 6) & 0x3F) | 0x80) as u8);
        out.push(((ch & 0x3F) | 0x80) as u8);
    }
}

/// Port of NStr::HtmlDecode for UTF-8 / ASCII input.
pub fn html_decode(s: &[u8]) -> Vec<u8> {
    let e = s.len();
    let mut out = Vec::with_capacity(e);
    let mut i = 0usize;
    while i < e {
        let ch = s[i];
        i += 1;
        if i != e && ch == b'&' {
            let mut itmp = i;
            let mut end_of_entity = i;
            let mut ent = s[itmp].is_ascii_alphabetic();
            let mut dec = false;
            if !ent && s[itmp] == b'#' {
                itmp += 1;
                dec = itmp != e && s[itmp].is_ascii_digit();
            }
            let mut hex = false;
            if !dec && itmp != e && (s[itmp] == b'x' || s[itmp] == b'X') {
                itmp += 1;
                hex = itmp != e && s[itmp].is_ascii_hexdigit();
            }
            let start_of_entity = itmp;
            if itmp != e && (ent || dec || hex) {
                let mut len = 0;
                while len < 16 && itmp != e {
                    let c = s[itmp];
                    if c == b'&' || c == b'#' {
                        break;
                    }
                    if c == b';' {
                        end_of_entity = itmp;
                        break;
                    }
                    ent = ent && c.is_ascii_alphanumeric();
                    dec = dec && c.is_ascii_digit();
                    hex = hex && c.is_ascii_hexdigit();
                    len += 1;
                    itmp += 1;
                }
                if end_of_entity != i && (ent || dec || hex) {
                    let mut uch: u32 = 0;
                    let mut parsed = false;
                    if ent {
                        let name = &s[start_of_entity..end_of_entity];
                        if let Some(&(u, _)) = HTML_ENTITIES.iter().find(|(_, n)| n.as_bytes() == name) {
                            uch = u;
                            parsed = true;
                        }
                    } else {
                        parsed = true;
                        for &c in &s[start_of_entity..end_of_entity] {
                            let mut ud = c as u32;
                            if dec {
                                uch = uch.wrapping_mul(10).wrapping_add(ud.wrapping_sub(b'0' as u32));
                            } else if hex {
                                if c.is_ascii_digit() {
                                    ud -= b'0' as u32;
                                } else if (b'a'..=b'f').contains(&c) {
                                    ud = ud - b'a' as u32 + 10;
                                } else if (b'A'..=b'F').contains(&c) {
                                    ud = ud - b'A' as u32 + 10;
                                }
                                uch = uch.wrapping_mul(16).wrapping_add(ud);
                            }
                        }
                    }
                    if parsed {
                        append_utf8(&mut out, uch);
                        i = end_of_entity + 1;
                        continue;
                    }
                }
            }
        }
        out.push(ch);
    }
    out
}

/// Port of x_CleanAndCompress (create_defline.cpp). Bytes are compared as C `char`.
pub fn clean_and_compress(input: &[u8], is_prot: bool) -> Vec<u8> {
    let mut start = 0usize;
    let mut left = input.len();
    while left > 0 && input[start] == b' ' {
        start += 1;
        left -= 1;
    }
    while left > 0 && input[start + left - 1] == b' ' {
        left -= 1;
    }
    let mut out: Vec<u8> = Vec::with_capacity(left);
    if left < 1 {
        return out;
    }
    let src = &input[start..start + left];
    let get = |k: usize| -> u8 { if k < src.len() { src[k] } else { 0 } };
    let mut inp = 0usize;
    let mut curr = get(inp);
    inp += 1;
    left -= 1;
    let mut prev = curr;
    while left > 0 {
        let mut next = get(inp);
        inp += 1;
        match (prev, next) {
            (b',', b',') => {
                out.push(curr);
                prev = next;
                next = b' ';
            }
            (b' ', b' ') | (b' ', b')') => {
                prev = next;
            }
            (b'(', b' ') => {
                next = curr;
                prev = curr;
            }
            (b' ', b',') | (b' ', b';') => {
                out.push(next);
                next = curr;
                prev = curr;
            }
            (b',', b' ') => {
                out.push(curr);
                out.push(b' ');
                while next == b' ' || next == b',' {
                    next = get(inp);
                    inp += 1;
                    left -= 1;
                }
                prev = next;
            }
            (b';', b' ') => {
                out.push(curr);
                out.push(b' ');
                while next == b' ' || next == b';' {
                    next = get(inp);
                    inp += 1;
                    left -= 1;
                }
                prev = next;
            }
            _ => {
                out.push(curr);
                prev = next;
            }
        }
        curr = next;
        left -= 1;
    }
    if curr > 0 && curr < 0x80 && curr != b' ' {
        out.push(curr);
    }
    if is_prot {
        out = replace_all(&out, b". [", b" [");
        out = replace_all(&out, b", [", b" [");
    }
    out
}

/// NStr::ReplaceInPlace (left to right, non-overlapping).
fn replace_all(s: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        if s[i..].starts_with(from) {
            out.extend_from_slice(to);
            i += from.len();
        } else {
            out.push(s[i]);
            i += 1;
        }
    }
    out
}
