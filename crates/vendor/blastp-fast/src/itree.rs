//! Port of blast_itree.c: the interval tree used for HSP containment tests in the
//! preliminary gapped stage and the traceback stage (protein, one strand per query).

use crate::types::Hsp;

/// The HSP fields the tree reads. NCBI stores `BlastHSP*`; HSPs are immutable while in the tree,
/// so a copy is equivalent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeHsp {
    pub q_off: i32,
    pub q_end: i32,
    pub s_off: i32,
    pub s_end: i32,
    pub score: i32,
}

impl TreeHsp {
    pub fn from_hsp(h: &Hsp) -> TreeHsp {
        TreeHsp {
            q_off: h.query.offset,
            q_end: h.query.end,
            s_off: h.subject.offset,
            s_end: h.subject.end,
            score: h.score,
        }
    }
}

/// EITreeIndexMethod (the protein-relevant values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexMethod {
    QueryAndSubject,
    QueryOnly,
}

/// Conservative bounding box of all HSPs stored inside a midpoint subject-tree.
#[derive(Clone, Copy, Debug)]
struct Envelope {
    min_q: i32,
    max_q: i32,
    min_s: i32,
    max_s: i32,
    max_score: i32,
}

impl Default for Envelope {
    fn default() -> Self {
        Envelope {
            min_q: i32::MAX,
            max_q: i32::MIN,
            min_s: i32::MAX,
            max_s: i32::MIN,
            max_score: i32::MIN,
        }
    }
}

impl Envelope {
    #[inline]
    fn expand(&mut self, h: &TreeHsp) {
        if h.q_off < self.min_q { self.min_q = h.q_off; }
        if h.q_end > self.max_q { self.max_q = h.q_end; }
        if h.s_off < self.min_s { self.min_s = h.s_off; }
        if h.s_end > self.max_s { self.max_s = h.s_end; }
        if h.score > self.max_score { self.max_score = h.score; }
    }

    #[inline]
    fn may_contain(&self, h: &TreeHsp) -> bool {
        h.score <= self.max_score
            && self.min_q <= h.q_off
            && self.max_q >= h.q_end
            && self.min_s <= h.s_off
            && self.max_s >= h.s_end
    }

    #[inline]
    fn may_have_endpoint(&self, h: &TreeHsp, which_end: Dir) -> bool {
        if self.max_score == i32::MIN {
            return false;
        }
        if which_end == Dir::Left {
            h.q_off >= self.min_q && h.q_off <= self.max_q && h.s_off >= self.min_s && h.s_off <= self.max_s
        } else {
            h.q_end >= self.min_q && h.q_end <= self.max_q && h.s_end >= self.min_s && h.s_end <= self.max_s
        }
    }
}

/// SIntervalNode. For leaves `leftptr` holds the query strand offset of the HSP;
/// for internal subject-tree roots `env` holds a conservative bounding box of all HSPs inside.
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    leftend: i32,
    rightend: i32,
    leftptr: i32,
    midptr: i32,
    rightptr: i32,
    hsp: Option<TreeHsp>,
    env: Envelope,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    Left,
    Right,
    Neither,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Best {
    None,
    In,
    Tree,
}

#[inline]
fn ep_bloom_bit(query_start: i32, q: i32, s: i32) -> usize {
    let h = (q as u32)
        .wrapping_mul(2_654_435_761)
        ^ (s as u32).wrapping_mul(2_246_822_519)
        ^ (query_start as u32).wrapping_mul(3_266_489_917);
    (h >> 20) as usize // 12 bits -> 0..4096
}

/// BlastIntervalTree.
#[derive(Clone, Debug)]
pub struct IntervalTree {
    nodes: Vec<Node>,
    num_used: usize,
    s_min: i32,
    s_max: i32,
    left_ep_bloom: [u64; 64],
    right_ep_bloom: [u64; 64],
    ep_dirty: bool,
    replacements: u64,
}

impl IntervalTree {
    /// Port of Blast_IntervalTreeInit (blast_itree.c).
    pub fn new(q_start: i32, q_end: i32, s_start: i32, s_end: i32) -> IntervalTree {
        let mut t = IntervalTree {
            nodes: Vec::with_capacity(100),
            num_used: 0,
            s_min: s_start,
            s_max: s_end,
            left_ep_bloom: [0u64; 64],
            right_ep_bloom: [0u64; 64],
            ep_dirty: false,
            replacements: 0,
        };
        t.root_node_init(q_start, q_end);
        t
    }

    #[inline]
    pub fn replacements(&self) -> u64 {
        self.replacements
    }

    /// Port of Blast_IntervalTreeReset (blast_itree.c).
    pub fn reset(&mut self) {
        self.num_used = 1;
        let root = &mut self.nodes[0];
        root.leftptr = 0;
        root.midptr = 0;
        root.rightptr = 0;
        root.hsp = None;
        root.env = Envelope::default();
        self.replacements = 0;
        if self.ep_dirty {
            self.left_ep_bloom.fill(0);
            self.right_ep_bloom.fill(0);
            self.ep_dirty = false;
        }
    }

    /// Re-initialise with new bounds, keeping the node pool (equivalent to Free + Init).
    pub fn reinit(&mut self, q_start: i32, q_end: i32, s_start: i32, s_end: i32) {
        self.num_used = 0;
        self.s_min = s_start;
        self.s_max = s_end;
        self.replacements = 0;
        if self.ep_dirty {
            self.left_ep_bloom.fill(0);
            self.right_ep_bloom.fill(0);
            self.ep_dirty = false;
        }
        self.root_node_init(q_start, q_end);
    }

    /// Port of s_IntervalNodeInit (blast_itree.c).
    fn node_init(&mut self, parent_index: usize, dir: Dir) -> usize {
        let new_index = self.num_used;
        self.num_used += 1;
        if new_index == self.nodes.len() {
            self.nodes.push(Node::default());
        }
        if dir == Dir::Neither {
            return new_index;
        }
        let parent = self.nodes[parent_index];
        let midpt = (parent.leftend + parent.rightend) / 2;
        let n = &mut self.nodes[new_index];
        n.leftptr = 0;
        n.midptr = 0;
        n.rightptr = 0;
        n.hsp = None;
        n.env = Envelope::default();
        if dir == Dir::Left {
            n.leftend = parent.leftend;
            n.rightend = midpt;
        } else {
            n.leftend = midpt + 1;
            n.rightend = parent.rightend;
        }
        new_index
    }

    /// Port of s_IntervalRootNodeInit (blast_itree.c).
    fn root_node_init(&mut self, region_start: i32, region_end: i32) -> usize {
        let idx = self.node_init(0, Dir::Neither);
        let n = &mut self.nodes[idx];
        n.leftptr = 0;
        n.midptr = 0;
        n.rightptr = 0;
        n.hsp = None;
        n.env = Envelope::default();
        n.leftend = region_start;
        n.rightend = region_end;
        idx
    }

    /// Port of BlastIntervalTreeAddHSP (blast_itree.c). `query_start` is the offset of the
    /// query strand containing the HSP (s_GetQueryStrandOffset; 0 for a single protein query).
    pub fn add_hsp(&mut self, hsp: &Hsp, query_start: i32, index_method: IndexMethod) {
        self.add(TreeHsp::from_hsp(hsp), query_start, index_method)
    }

    pub fn add(&mut self, hsp: TreeHsp, query_start: i32, index_method: IndexMethod) {
        let mut region_start = query_start + hsp.q_off;
        let mut region_end = query_start + hsp.q_end;
        assert!(region_start >= self.nodes[0].leftend && region_end <= self.nodes[0].rightend);
        assert!(hsp.q_off <= hsp.q_end && hsp.s_off <= hsp.s_end);

        if index_method == IndexMethod::QueryAndSubject {
            assert!(hsp.s_off >= self.s_min && hsp.s_end <= self.s_max);
            let bl = ep_bloom_bit(query_start, hsp.q_off, hsp.s_off);
            let br = ep_bloom_bit(query_start, hsp.q_end, hsp.s_end);
            if self.ep_dirty {
                if (self.left_ep_bloom[bl >> 6] & (1u64 << (bl & 63))) != 0
                    && self.has_hsp_endpoint(&hsp, query_start, Dir::Left)
                {
                    return;
                }
                if (self.right_ep_bloom[br >> 6] & (1u64 << (br & 63))) != 0
                    && self.has_hsp_endpoint(&hsp, query_start, Dir::Right)
                {
                    return;
                }
            }
            self.left_ep_bloom[bl >> 6] |= 1u64 << (bl & 63);
            self.right_ep_bloom[br >> 6] |= 1u64 << (br & 63);
            self.ep_dirty = true;
        }

        let mut index_subject_range = false;
        let mut root_index = 0usize;
        let new_index = self.node_init(0, Dir::Neither);
        {
            let n = &mut self.nodes[new_index];
            n.leftptr = query_start;
            n.midptr = 0;
            n.hsp = Some(hsp);
        }

        loop {
            let root = self.nodes[root_index];
            let middle = (root.leftend + root.rightend) / 2;
            let old_index;
            let which_half;
            if region_end < middle {
                if root.leftptr == 0 {
                    self.nodes[root_index].leftptr = new_index as i32;
                    return;
                }
                old_index = root.leftptr as usize;
                if self.nodes[old_index].hsp.is_none() {
                    root_index = old_index;
                    continue;
                }
                which_half = Dir::Left;
            } else if region_start > middle {
                if root.rightptr == 0 {
                    self.nodes[root_index].rightptr = new_index as i32;
                    return;
                }
                old_index = root.rightptr as usize;
                if self.nodes[old_index].hsp.is_none() {
                    root_index = old_index;
                    continue;
                }
                which_half = Dir::Right;
            } else {
                if index_subject_range || index_method == IndexMethod::QueryOnly {
                    self.nodes[new_index].midptr = self.nodes[root_index].midptr;
                    self.nodes[root_index].midptr = new_index as i32;
                    return;
                }
                index_subject_range = true;
                if self.nodes[root_index].midptr == 0 {
                    let mid_index = self.root_node_init(self.s_min, self.s_max);
                    self.nodes[root_index].midptr = mid_index as i32;
                }
                root_index = self.nodes[root_index].midptr as usize;
                self.nodes[root_index].env.expand(&hsp);
                region_start = hsp.s_off;
                region_end = hsp.s_end;
                continue;
            }

            let mid_index = self.node_init(root_index, which_half);
            let old_hsp = self.nodes[old_index].hsp.unwrap();
            if which_half == Dir::Left {
                self.nodes[root_index].leftptr = mid_index as i32;
            } else {
                self.nodes[root_index].rightptr = mid_index as i32;
            }
            let (old_region_start, old_region_end) = if index_subject_range {
                (old_hsp.s_off, old_hsp.s_end)
            } else {
                let qs = self.nodes[old_index].leftptr;
                (qs + old_hsp.q_off, qs + old_hsp.q_end)
            };
            root_index = mid_index;
            let middle = (self.nodes[root_index].leftend + self.nodes[root_index].rightend) / 2;
            if old_region_end < middle {
                self.nodes[mid_index].leftptr = old_index as i32;
            } else if old_region_start > middle {
                self.nodes[mid_index].rightptr = old_index as i32;
            } else if index_subject_range || index_method == IndexMethod::QueryOnly {
                self.nodes[mid_index].midptr = old_index as i32;
            } else {
                let mid_index2 = self.root_node_init(self.s_min, self.s_max);
                self.nodes[mid_index2].env.expand(&old_hsp);
                let ors = old_hsp.s_off;
                let ore = old_hsp.s_end;
                self.nodes[mid_index].midptr = mid_index2 as i32;
                let m2 = (self.nodes[mid_index2].leftend + self.nodes[mid_index2].rightend) / 2;
                if ore < m2 {
                    self.nodes[mid_index2].leftptr = old_index as i32;
                } else if ors > m2 {
                    self.nodes[mid_index2].rightptr = old_index as i32;
                } else {
                    self.nodes[mid_index2].midptr = old_index as i32;
                }
            }
        }
    }

    /// Port of s_HSPsHaveCommonEndpoint (blast_itree.c), protein (subject frame always 0).
    fn common_endpoint(in_hsp: &TreeHsp, in_q_start: i32, tree_hsp: &TreeHsp, tree_q_start: i32, which_end: Dir) -> Best {
        if in_q_start != tree_q_start {
            return Best::None;
        }
        let matched = if which_end == Dir::Left {
            in_hsp.q_off == tree_hsp.q_off && in_hsp.s_off == tree_hsp.s_off
        } else {
            in_hsp.q_end == tree_hsp.q_end && in_hsp.s_end == tree_hsp.s_end
        };
        if !matched {
            return Best::None;
        }
        if in_hsp.score > tree_hsp.score {
            return Best::In;
        }
        if in_hsp.score < tree_hsp.score {
            return Best::Tree;
        }
        let in_q = in_hsp.q_end - in_hsp.q_off;
        let tr_q = tree_hsp.q_end - tree_hsp.q_off;
        if in_q > tr_q {
            return Best::Tree;
        }
        if in_q < tr_q {
            return Best::In;
        }
        let in_s = in_hsp.s_end - in_hsp.s_off;
        let tr_s = tree_hsp.s_end - tree_hsp.s_off;
        if in_s > tr_s {
            return Best::Tree;
        }
        if in_s < tr_s {
            return Best::In;
        }
        Best::Tree
    }

    /// Shared descent of s_IntervalTreeHasHSPEndpoint / s_MidpointTreeHasHSPEndpoint
    /// (blast_itree.c). `midpoint_lists` selects the subject-tree variant whose midpoint
    /// lists are linked lists of leaves.
    fn has_endpoint_from(&mut self, mut root_index: usize, in_hsp: &TreeHsp, in_q_start: i32, which_end: Dir, subject_tree: bool) -> bool {
        let target_offset = match (subject_tree, which_end) {
            (false, Dir::Left) => in_q_start + in_hsp.q_off,
            (false, _) => in_q_start + in_hsp.q_end,
            (true, Dir::Left) => in_hsp.s_off,
            (true, _) => in_hsp.s_end,
        };
        loop {
            let root = self.nodes[root_index];
            debug_assert!(target_offset >= root.leftend && target_offset <= root.rightend);
            if subject_tree {
                let mut tmp_index = root.midptr as usize;
                let mut list_node = root_index;
                while tmp_index != 0 {
                    let next = self.nodes[tmp_index];
                    let best = Self::common_endpoint(in_hsp, in_q_start, next.hsp.as_ref().unwrap(), next.leftptr, which_end);
                    let following = next.midptr;
                    if best == Best::Tree {
                        return true;
                    } else if best == Best::In {
                        self.nodes[list_node].midptr = following;
                        self.replacements += 1;
                    }
                    list_node = tmp_index;
                    tmp_index = following as usize;
                }
            } else if root.midptr != 0 {
                let mp = root.midptr as usize;
                let mnode = &self.nodes[mp];
                if (mnode.hsp.is_some() || mnode.env.may_have_endpoint(in_hsp, which_end))
                    && self.has_endpoint_from(mp, in_hsp, in_q_start, which_end, true)
                {
                    return true;
                }
            }

            let midpt = (root.leftend + root.rightend) / 2;
            let tmp_index = if target_offset < midpt {
                root.leftptr
            } else if target_offset > midpt {
                root.rightptr
            } else {
                0
            };
            if tmp_index == 0 {
                return false;
            }
            let next = self.nodes[tmp_index as usize];
            if let Some(th) = next.hsp.as_ref() {
                let best = Self::common_endpoint(in_hsp, in_q_start, th, next.leftptr, which_end);
                if best == Best::Tree {
                    return true;
                } else if best == Best::In {
                    if target_offset < midpt {
                        self.nodes[root_index].leftptr = 0;
                    } else if target_offset > midpt {
                        self.nodes[root_index].rightptr = 0;
                    }
                    self.replacements += 1;
                    return false;
                }
                return false;
            }
            root_index = tmp_index as usize;
        }
    }

    /// Port of s_IntervalTreeHasHSPEndpoint (blast_itree.c).
    fn has_hsp_endpoint(&mut self, in_hsp: &TreeHsp, in_q_start: i32, which_end: Dir) -> bool {
        self.has_endpoint_from(0, in_hsp, in_q_start, which_end, false)
    }

    /// Port of s_HSPIsContained (blast_itree.c), protein (subject frame always 0).
    fn is_contained(in_hsp: &TreeHsp, in_q_start: i32, tree_hsp: &TreeHsp, tree_q_start: i32, min_diag_separation: i32) -> bool {
        if in_q_start != tree_q_start {
            return false;
        }
        let contained = |a: i32, b: i32, c: i32, d: i32, e: i32, f: i32| (a <= c && b >= c) && (d <= f && e >= f);
        if in_hsp.score <= tree_hsp.score
            && contained(tree_hsp.q_off, tree_hsp.q_end, in_hsp.q_off, tree_hsp.s_off, tree_hsp.s_end, in_hsp.s_off)
            && contained(tree_hsp.q_off, tree_hsp.q_end, in_hsp.q_end, tree_hsp.s_off, tree_hsp.s_end, in_hsp.s_end)
        {
            if min_diag_separation == 0 {
                return true;
            }
            let close = |q1: i32, s1: i32, q2: i32, s2: i32| ((q1 - s1) - (q2 - s2)).abs() < min_diag_separation;
            if close(tree_hsp.q_off, tree_hsp.s_off, in_hsp.q_off, in_hsp.s_off)
                || close(tree_hsp.q_end, tree_hsp.s_end, in_hsp.q_end, in_hsp.s_end)
            {
                return true;
            }
        }
        false
    }

    /// Port of s_MidpointTreeContainsHSP (blast_itree.c).
    fn midpoint_tree_contains(&self, root_index: usize, in_hsp: &TreeHsp, in_q_start: i32, min_diag_separation: i32) -> bool {
        let mut node = &self.nodes[root_index];
        let region_start = in_hsp.s_off;
        let region_end = in_hsp.s_end;
        while node.hsp.is_none() {
            let mut tmp_index = node.midptr;
            while tmp_index != 0 {
                let tmp = &self.nodes[tmp_index as usize];
                if Self::is_contained(in_hsp, in_q_start, tmp.hsp.as_ref().unwrap(), tmp.leftptr, min_diag_separation) {
                    return true;
                }
                tmp_index = tmp.midptr;
            }
            let middle = (node.leftend + node.rightend) / 2;
            let next = if region_end < middle {
                node.leftptr
            } else if region_start > middle {
                node.rightptr
            } else {
                0
            };
            if next == 0 {
                return false;
            }
            node = &self.nodes[next as usize];
        }
        Self::is_contained(in_hsp, in_q_start, node.hsp.as_ref().unwrap(), node.leftptr, min_diag_separation)
    }

    /// Port of BlastIntervalTreeContainsHSP (blast_itree.c).
    pub fn contains_hsp(&self, hsp: &Hsp, query_start: i32, min_diag_separation: i32) -> bool {
        self.contains(&TreeHsp::from_hsp(hsp), query_start, min_diag_separation)
    }

    pub fn contains(&self, hsp: &TreeHsp, query_start: i32, min_diag_separation: i32) -> bool {
        let region_start = query_start + hsp.q_off;
        let region_end = query_start + hsp.q_end;
        debug_assert!(region_start >= self.nodes[0].leftend && region_end <= self.nodes[0].rightend);
        debug_assert!(hsp.s_off >= self.s_min && hsp.s_end <= self.s_max);
        let mut node = &self.nodes[0];
        while node.hsp.is_none() {
            if node.midptr > 0 {
                let mp = node.midptr as usize;
                let mnode = &self.nodes[mp];
                if (mnode.hsp.is_some() || mnode.env.may_contain(hsp))
                    && self.midpoint_tree_contains(mp, hsp, query_start, min_diag_separation)
                {
                    return true;
                }
            }
            let middle = (node.leftend + node.rightend) / 2;
            let next = if region_end < middle {
                node.leftptr
            } else if region_start > middle {
                node.rightptr
            } else {
                0
            };
            if next == 0 {
                return false;
            }
            node = &self.nodes[next as usize];
        }
        Self::is_contained(hsp, query_start, node.hsp.as_ref().unwrap(), node.leftptr, min_diag_separation)
    }
}
