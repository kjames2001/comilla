#!/usr/bin/env python3
"""Pure-python fallback LM: interpolated char trigram from a segmented corpus.

    ./export-venv/bin/python export/build_py_lm.py zh_corpus.txt zh_lm.pkl

Corpus format: output of build_lm.py (characters space-separated).
Scoring: Jelinek-Mercer P = .6*P3 + .3*P2 + .1*P1 (missing orders dropped
and weights renormalised), add-0.5 smoothing on the unigram floor.
"""
import math
import pickle
import sys
from collections import defaultdict

MIN_TRI = 2


def main():
    src, dst = sys.argv[1], sys.argv[2]
    uni, bi, tri = defaultdict(int), defaultdict(int), defaultdict(int)
    tri_ctx, bi_ctx = defaultdict(int), defaultdict(int)
    n_tok = 0
    with open(src, encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if len(toks) < 4:
                continue
            toks = ["<s>", "<s>"] + toks + ["</s>"]
            for i in range(1, len(toks)):
                c = toks[i]
                uni[c] += 1
                n_tok += 1
                if i >= 2:
                    b = (toks[i - 1], c)
                    bi[b] += 1
                    bi_ctx[toks[i - 1]] += 1
                if i >= 3:
                    t = (toks[i - 2], toks[i - 1], c)
                    tri[t] += 1
                    tri_ctx[(toks[i - 2], toks[i - 1])] += 1
    tri = {k: v for k, v in tri.items() if v >= MIN_TRI}
    with open(dst, "wb") as f:
        pickle.dump({"uni": dict(uni), "bi": dict(bi), "tri": tri,
                     "tri_ctx": dict(tri_ctx), "bi_ctx": dict(bi_ctx),
                     "n_tok": n_tok}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"tokens={n_tok} uni={len(uni)} bi={len(bi)} tri={len(tri)} -> {dst}",
          file=sys.stderr)


class PyLM:
    def __init__(self, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.uni, self.bi, self.tri = d["uni"], d["bi"], d["tri"]
        self.tri_ctx, self.bi_ctx = d["tri_ctx"], d["bi_ctx"]
        self.n = d["n_tok"]
        self.V = max(len(self.uni), 1)
        self.floor = 0.5 / (self.n + 0.5 * self.V)

    def logp(self, text):
        toks = ["<s>", "<s>"] + list(text) + ["</s>"]
        total = 0.0
        for i in range(2, len(toks)):
            c = toks[i]
            a, b = toks[i - 2], toks[i - 1]
            p1 = (self.uni.get(c, 0) * 1.0 + 0.5) / (self.n + 0.5 * self.V)
            p2 = p3 = None
            bc = self.bi.get((b, c))
            if bc is not None and self.bi_ctx.get(b):
                p2 = (bc + 0.5) / (self.bi_ctx[b] + 0.5 * self.V)
            tc = self.tri.get((a, b, c))
            if tc is not None and self.tri_ctx.get((a, b)):
                p3 = (tc + 0.5) / (self.tri_ctx[(a, b)] + 0.5 * self.V)
            # weighted interpolation over available orders
            num = den = 0.0
            if p3 is not None:
                num += 0.6 * p3
                den += 0.6
            if p2 is not None:
                num += 0.3 * p2
                den += 0.3
            num += 0.1 * p1
            den += 0.1
            total += math.log(num / den)
        return total


if __name__ == "__main__":
    main()
