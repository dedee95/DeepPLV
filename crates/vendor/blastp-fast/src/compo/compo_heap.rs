//! Port of compo_heap.c: the collection of redone matches for one query.

/// C `CMP(a,b)` on doubles/ints: 1, -1 or 0 (0 also for unordered NaN operands).
#[inline]
fn cmp_f(a: f64, b: f64) -> i32 {
    if a > b {
        1
    } else if a < b {
        -1
    } else {
        0
    }
}

#[inline]
fn cmp_i(a: i32, b: i32) -> i32 {
    if a > b {
        1
    } else if a < b {
        -1
    } else {
        0
    }
}

/// BlastCompo_HeapRecord: all alignments of the query to one subject sequence.
#[derive(Clone, Debug)]
struct HeapRecord<T> {
    best_evalue: f64,
    best_score: i32,
    subject_index: i32,
    these_alignments: Option<T>,
}

/// Port of s_CompoHeapRecordCompare (compo_heap.c): true if `place1` is worse.
#[inline]
fn s_compo_heap_record_compare<T>(place1: &HeapRecord<T>, place2: &HeapRecord<T>) -> bool {
    let mut result = cmp_f(place1.best_evalue, place2.best_evalue);
    if result == 0 {
        result = cmp_i(place2.best_score, place1.best_score);
        if result == 0 {
            result = cmp_i(place2.subject_index, place1.subject_index);
        }
    }
    result > 0
}

/// Port of s_CompoHeapifyDown (compo_heap.c); 1-based indices.
fn s_compo_heapify_down<T>(heap: &mut [HeapRecord<T>], top: usize, n: usize) {
    let mut largest = top;
    loop {
        let i = largest;
        let left = 2 * i;
        let right = 2 * i + 1;
        if left <= n && s_compo_heap_record_compare(&heap[left], &heap[i]) {
            largest = left;
        } else {
            largest = i;
        }
        if right <= n && s_compo_heap_record_compare(&heap[right], &heap[largest]) {
            largest = right;
        }
        if largest != i {
            heap.swap(i, largest);
        } else {
            break;
        }
    }
}

/// Port of s_CompoHeapifyUp (compo_heap.c).
fn s_compo_heapify_up<T>(heap: &mut [HeapRecord<T>], mut i: usize) {
    let mut parent = i / 2;
    while parent >= 1 && s_compo_heap_record_compare(&heap[i], &heap[parent]) {
        heap.swap(i, parent);
        i = parent;
        parent /= 2;
    }
}

/// BlastCompo_Heap: matches of one query, kept as an unordered list while it has fewer
/// than `heap_threshold` elements and as a binary heap (worst match on top) afterwards.
#[derive(Clone, Debug)]
pub struct BlastCompoHeap<T> {
    /// n
    pub n: i32,
    /// heapThreshold
    pub heap_threshold: i32,
    /// ecutoff
    pub ecutoff: f64,
    /// worstEvalue
    pub worst_evalue: f64,
    /// Element 0 is unused (1-based heap); `records.len() == n + 1`.
    records: Vec<HeapRecord<T>>,
    /// true if `records` is heap-ordered (C: heapArray != NULL), false if a list (array).
    is_heap: bool,
}

impl<T> BlastCompoHeap<T> {
    /// Port of BlastCompo_HeapInitialize (compo_heap.c).
    pub fn new(heap_threshold: i32, ecutoff: f64) -> BlastCompoHeap<T> {
        let cap = 100.min(heap_threshold.max(0)) as usize;
        let mut records = Vec::with_capacity(cap + 1);
        records.push(HeapRecord {
            best_evalue: 0.0,
            best_score: 0,
            subject_index: 0,
            these_alignments: None,
        });
        BlastCompoHeap {
            n: 0,
            heap_threshold,
            ecutoff,
            worst_evalue: 0.0,
            records,
            is_heap: false,
        }
    }

    /// Port of s_ConvertToHeap (compo_heap.c).
    fn s_convert_to_heap(&mut self) {
        if !self.is_heap {
            self.is_heap = true;
            let n = self.n as usize;
            for i in (1..=n / 2).rev() {
                s_compo_heapify_down(&mut self.records, i, n);
            }
        }
    }

    /// Port of BlastCompo_HeapWouldInsert (compo_heap.c).
    pub fn would_insert(&mut self, e_value: f64, score: i32, subject_index: i32) -> bool {
        if self.n < self.heap_threshold || e_value <= self.ecutoff || e_value < self.worst_evalue {
            true
        } else {
            if !self.is_heap {
                self.s_convert_to_heap();
            }
            let rec = HeapRecord::<T> {
                best_evalue: e_value,
                best_score: score,
                subject_index,
                these_alignments: None,
            };
            s_compo_heap_record_compare(&self.records[1], &rec)
        }
    }

    /// Port of s_CompHeapRecordInsertAtEnd (compo_heap.c).
    fn insert_at_end(&mut self, alignments: T, e_value: f64, score: i32, subject_index: i32) {
        self.n += 1;
        let rec = HeapRecord {
            best_evalue: e_value,
            best_score: score,
            subject_index,
            these_alignments: Some(alignments),
        };
        if self.records.len() > self.n as usize {
            self.records[self.n as usize] = rec;
        } else {
            self.records.push(rec);
        }
    }

    /// Port of BlastCompo_HeapInsert (compo_heap.c); returns the discarded alignments, if any.
    pub fn insert(
        &mut self,
        alignments: T,
        e_value: f64,
        score: i32,
        subject_index: i32,
    ) -> Option<T> {
        let mut discarded = None;
        if !self.is_heap && self.n >= self.heap_threshold {
            self.s_convert_to_heap();
        }
        if !self.is_heap {
            self.insert_at_end(alignments, e_value, score, subject_index);
            if self.worst_evalue < e_value {
                self.worst_evalue = e_value;
            }
        } else {
            if self.n < self.heap_threshold
                || (e_value <= self.ecutoff && self.worst_evalue <= self.ecutoff)
            {
                self.insert_at_end(alignments, e_value, score, subject_index);
                s_compo_heapify_up(&mut self.records, self.n as usize);
            } else {
                let rec = HeapRecord {
                    best_evalue: e_value,
                    best_score: score,
                    subject_index,
                    these_alignments: Some(alignments),
                };
                if s_compo_heap_record_compare(&self.records[1], &rec) {
                    let old = std::mem::replace(&mut self.records[1], rec);
                    discarded = old.these_alignments;
                } else {
                    discarded = rec.these_alignments;
                }
                s_compo_heapify_down(&mut self.records, 1, self.n as usize);
            }
            self.worst_evalue = self.records[1].best_evalue;
        }
        discarded
    }

    /// Port of BlastCompo_HeapFilledToCutoff (compo_heap.c).
    pub fn filled_to_cutoff(&self) -> bool {
        self.n >= self.heap_threshold && self.worst_evalue <= self.ecutoff
    }

    /// Port of BlastCompo_HeapPop (compo_heap.c): remove and return the worst match.
    pub fn pop(&mut self) -> Option<T> {
        self.s_convert_to_heap();
        if self.n > 0 {
            let n = self.n as usize;
            let results = if n > 1 {
                self.records.swap(1, n);
                let r = self.records.pop().and_then(|r| r.these_alignments);
                self.n -= 1;
                s_compo_heapify_down(&mut self.records, 1, self.n as usize);
                r
            } else {
                self.n -= 1;
                self.records.pop().and_then(|r| r.these_alignments)
            };
            self.records.truncate(self.n as usize + 1);
            results
        } else {
            None
        }
    }
}
