#!/usr/bin/env python3
"""Compare two blastp -outfmt 6 files line by line (per query, order-sensitive).

usage: compare_tabular.py reference.tsv candidate.tsv [--show N]
Prints exact-line parity, per-query top-hit parity, and the first differing lines.
"""
import sys
from collections import OrderedDict


def load(path):
    per_q = OrderedDict()
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                continue
            line = line.rstrip('\n')
            if not line:
                continue
            per_q.setdefault(line.split('\t', 1)[0], []).append(line)
    return per_q


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    show = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 10
    ref, cand = load(sys.argv[1]), load(sys.argv[2])
    n_ref = sum(len(v) for v in ref.values())
    n_cand = sum(len(v) for v in cand.values())
    same = 0
    top_same = 0
    q_exact = 0
    diffs = []
    for q, rl in ref.items():
        cl = cand.get(q, [])
        k = sum(1 for a, b in zip(rl, cl) if a == b)
        same += k
        if rl and cl and rl[0] == cl[0]:
            top_same += 1
        if rl == cl:
            q_exact += 1
        elif len(diffs) < show:
            for i, (a, b) in enumerate(zip(rl + [''] * len(cl), cl + [''] * len(rl))):
                if a != b:
                    diffs.append((q, i, a, b))
                    break
    extra = [q for q in cand if q not in ref]
    print(f"lines: ref={n_ref} cand={n_cand} identical_in_place={same} ({100.0 * same / max(n_ref, 1):.3f}%)")
    print(f"queries: ref={len(ref)} exact={q_exact} top_hit_identical={top_same} extra_in_cand={len(extra)}")
    for q, i, a, b in diffs:
        print(f"--- {q} line {i}\n  ref : {a}\n  cand: {b}")
    sys.exit(0 if same == n_ref == n_cand and not extra else 1)


if __name__ == '__main__':
    main()
