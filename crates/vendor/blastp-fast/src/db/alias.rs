//! Database name resolution and alias (`.pal`) expansion, following seqdbalias.cpp /
//! seqdbcommon.cpp (search path = cwd, then each `BLASTDB` entry).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Item visited by [`AliasNode::walk`]: an alias-file value or a volume base path.
pub(super) enum Walk<'a> {
    Value(&'a str),
    Volume(&'a str),
}

/// One alias node: key/value pairs, child alias nodes and volume base paths (normalized).
#[derive(Default)]
pub(super) struct AliasNode {
    pub values: Vec<(String, String)>,
    pub subnodes: Vec<AliasNode>,
    pub vols: Vec<String>,
}

impl AliasNode {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// Port of CSeqDBAliasNode::WalkNodes (walker form): a node that sets `key` contributes its value
    /// and stops; otherwise sub-nodes then volumes are visited.
    pub fn walk<'a>(&'a self, key: &str, f: &mut dyn FnMut(Walk<'a>)) {
        if let Some(v) = self.get(key) {
            f(Walk::Value(v));
            return;
        }
        for s in &self.subnodes {
            s.walk(key, f);
        }
        for v in &self.vols {
            f(Walk::Volume(v));
        }
    }

    fn collect_vols(&self, out: &mut HashSet<String>) {
        out.extend(self.vols.iter().cloned());
        for s in &self.subnodes {
            s.collect_vols(out);
        }
    }

    fn check_filters(&self) -> Result<(), String> {
        const UNSUPPORTED: [&str; 12] = [
            "GILIST", "TILIST", "SEQIDLIST", "TAXIDLIST", "OIDLIST", "FIRST_OID", "LAST_OID", "MEMB_BIT", "MASKLIST",
            "STATS_NSEQ", "STATS_TOTLEN", "STATS_VOLLEN",
        ];
        for (k, _) in &self.values {
            if UNSUPPORTED.contains(&k.as_str()) {
                return Err(format!("alias file key {} is not supported", k));
            }
        }
        for s in &self.subnodes {
            s.check_filters()?;
        }
        Ok(())
    }
}

fn exists(p: &Path) -> bool {
    std::fs::metadata(p).map(|m| m.is_file()).unwrap_or(false)
}

fn with_ext(base: &str, ext: &str) -> PathBuf {
    PathBuf::from(format!("{}.{}", base, ext))
}

fn cwd() -> Result<String, String> {
    let c = std::env::current_dir().map_err(|e| format!("cannot get current directory: {}", e))?;
    Ok(std::fs::canonicalize(&c).unwrap_or(c).to_string_lossy().into_owned())
}

/// CDirEntry::NormalizePath(dir, eFollowLinks) + "/" + basename.
fn normalize_base(base: &str) -> String {
    let p = Path::new(base);
    let dir = match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
    format!("{}/{}", dir.to_string_lossy(), name)
}

fn basename(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

/// SeqDB_CombinePath(one, two).
fn combine(one: &str, two: &str) -> String {
    if one.is_empty() || two.starts_with('/') {
        return two.to_string();
    }
    if one.ends_with('/') {
        format!("{}{}", one, two)
    } else {
        format!("{}/{}", one, two)
    }
}

/// CSeqDBAtlas::GenerateSearchPath (without the .ncbirc entry).
fn search_path() -> Result<String, String> {
    let mut path = cwd()?;
    path.push(':');
    if let Ok(b) = std::env::var("BLASTDB") {
        path.push_str(&b);
    }
    path.push(':');
    Ok(path)
}

/// SeqDB_SplitQuoted: split on spaces, honouring double quotes.
pub(super) fn split_quoted(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in s.chars() {
        if c == '"' {
            quoted = !quoted;
            continue;
        }
        if c == ' ' && !quoted {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// s_SeqDB_TryPaths for a protein database: first road where `<road>/<name>.pal` or `.pin` exists.
fn resolve_name(name: &str) -> Result<String, String> {
    let sp = search_path()?;
    for road in sp.split(':').filter(|r| !r.is_empty()) {
        let attempt = combine(road, name);
        if exists(&with_ext(&attempt, "pal")) || exists(&with_ext(&attempt, "pin")) {
            return Ok(attempt);
        }
    }
    Err(format!("No alias or index file found for protein database [{}] in search path [{}]", name, sp))
}

fn read_alias(path: &Path, stack: &mut Vec<PathBuf>) -> Result<AliasNode, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read alias file {}: {}", path.display(), e))?;
    let mut node = AliasNode::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (k, v) = match line.find([' ', '\t']) {
            Some(i) => (&line[..i], line[i..].trim()),
            None => (line, ""),
        };
        node.values.push((k.to_string(), v.to_string()));
    }
    let dblist = node.get("DBLIST").unwrap_or("").to_string();
    let tokens = split_quoted(&dblist);
    let this = path.to_string_lossy().into_owned();
    let this_base = this.strip_suffix(".pal").unwrap_or(&this).to_string();
    if tokens.is_empty() {
        return Err(format!("No database names were found in alias file [{}].", this_base));
    }
    let dir = Path::new(&this_base).parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
    stack.push(path.to_path_buf());
    for t in tokens {
        if !t.contains('/') && t == basename(&this_base) {
            let n = normalize_base(&this_base);
            if !node.vols.contains(&n) {
                node.vols.push(n);
            }
            continue;
        }
        let base = if t.starts_with('/') { t.clone() } else { combine(if dir.is_empty() { "." } else { &dir }, &t) };
        let pal = with_ext(&base, "pal");
        if exists(&pal) {
            if stack.iter().any(|p| p == &pal) {
                return Err("Illegal configuration: DB alias files are mutually recursive.".into());
            }
            node.subnodes.push(read_alias(&pal, stack)?);
            continue;
        }
        let local = combine(&cwd()?, basename(&t));
        let found = if exists(&with_ext(&local, "pin")) {
            local
        } else if exists(&with_ext(&base, "pin")) {
            base
        } else {
            return Err(format!(
                "No alias or index file found for protein database [{}] in search path [{}]",
                t,
                search_path()?
            ));
        };
        let n = normalize_base(&found);
        if !node.vols.contains(&n) {
            node.vols.push(n);
        }
    }
    stack.pop();
    Ok(node)
}

/// Resolve a `-db` argument (one or more space-separated names) into the alias tree and the
/// sorted volume list (SeqDB_CompareVolume order).
pub(super) fn resolve(db: &str) -> Result<(AliasNode, Vec<String>), String> {
    let names = split_quoted(db);
    if names.is_empty() {
        return Err("No database names were passed to CSeqDB::CSeqDB().".into());
    }
    let mut root = AliasNode::default();
    let mut stack = Vec::new();
    for name in &names {
        let resolved = resolve_name(name)?;
        let pal = with_ext(&resolved, "pal");
        if exists(&pal) {
            root.subnodes.push(read_alias(&pal, &mut stack)?);
            continue;
        }
        let mut found = None;
        if !name.contains('/') {
            let local = combine(&cwd()?, basename(&resolved));
            if exists(&with_ext(&local, "pin")) {
                found = Some(local);
            }
        }
        let found = match found {
            Some(f) => f,
            None => resolved,
        };
        let n = normalize_base(&found);
        if !root.vols.contains(&n) {
            root.vols.push(n);
        }
    }
    root.check_filters()?;
    let mut set = HashSet::new();
    root.collect_vols(&mut set);
    let mut vols: Vec<String> = set.into_iter().collect();
    vols.sort_by(|a, b| basename(a).cmp(basename(b)).then_with(|| a.cmp(b)));
    Ok((root, vols))
}
