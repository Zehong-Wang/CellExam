"""Distribution of the double perturbations of Norman 2019 (K562, CRISPRa), before any task is built.

  python -I scripts/perturbation/double_dist.py

Uses the pipeline build norman2019_k562_crispra (split 0, halves A / B) and the same strength gate as the single
perturbations (>= 10 half-A cells and more changed genes, |z| > 3 with the target windows left out, than the 95%
bound of control-cell noise at the same cell number). Prints: units and cells; how many singles / pairs pass; the
genes of the pairs (pairs per gene); and how far a pair's response is from the sum of its two single responses
(the additive rule), next to the split-half agreement of the pair itself. Writes $VCB_OUT/double_v0/distribution.txt
and units.csv. Nothing is asked to a model.
"""
import collections, io, os, sys
from contextlib import redirect_stdout
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p0_common import PIPE, UNNAMED, load, responses, control_cp10k
from build_p0 import MIN_CTRL
from vcbench import cards

D = "norman2019_k562_crispra"
OUT = os.environ["VCB_OUT"] + "/double_v0"


def topset(v, idx, k, sign):
    vv = sign * np.nan_to_num(v[idx], nan=-np.inf); o = np.argsort(-vv)[:k]
    return {int(idx[i]) for i in o if vv[i] > 0}


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg, P = load(D)
    S = cards.prepare(cfg, f"{PIPE}/{D}")
    ut, genes = S["ut"], np.array(S["genes"])
    pert = (ut["kind"] == "perturbation").to_numpy()
    U = pd.DataFrame({"unit": ut.index, "n_cells": ut["n_cells"].to_numpy(), "n_halfA": S["n"][0], "nchg_A": S["nchg"][0],
                      "q95_A": S["q95"][0]})[pert].set_index("unit")
    U["pair"] = U.index.str.contains(r"\+")
    U["passes"] = (U.n_halfA >= cards.MIN_CELLS) & (U.nchg_A > U.q95_A)
    U.to_csv(f"{OUT}/units.csv")
    singles, pairs = U[~U.pair], U[U.pair]
    parts = {p: p.split("+") for p in pairs.index}
    both_single = [p for p, (a, b) in parts.items() if a in singles.index and b in singles.index]
    both_pass = [p for p in both_single if singles.at[parts[p][0], "passes"] and singles.at[parts[p][1], "passes"]]
    q = lambda x: f"median {np.median(x):.0f} (25-75%: {np.percentile(x, 25):.0f}-{np.percentile(x, 75):.0f}; range {np.min(x):.0f}-{np.max(x):.0f})"  # noqa: E731
    print(f"Norman 2019, K562, CRISPRa: {len(singles)} single and {len(pairs)} double perturbations "
          f"(units in the pipeline; {int((ut['kind'] == 'control').sum())} control unit(s))")
    print(f"cells per unit, singles: {q(singles.n_cells)}")
    print(f"cells per unit, pairs:   {q(pairs.n_cells)}")
    print(f"changed genes (half A, |z| > 3), singles: {q(singles.nchg_A)}")
    print(f"changed genes (half A, |z| > 3), pairs:   {q(pairs.nchg_A)}")
    print(f"pass the strength gate: singles {int(singles.passes.sum())} of {len(singles)}, pairs {int(pairs.passes.sum())} of {len(pairs)}")
    print(f"pairs with both singles measured: {len(both_single)}; ... and both singles pass: {len(both_pass)}; "
          f"... and the pair passes too: {sum(pairs.at[p, 'passes'] for p in both_pass)}")
    g = collections.Counter(x for p in pairs.index for x in parts[p])
    print(f"genes in the pairs: {len(g)}; pairs per gene: {q(list(g.values()))}; most frequent: "
          + ", ".join(f"{k} {v}" for k, v in g.most_common(8)))

    # ---- additivity: pair response vs the sum of its two single responses ----
    use = [p for p in both_pass if pairs.at[p, "passes"]]
    units = list(dict.fromkeys(use + [x for p in use for x in parts[p]]))
    rows = ut.index.get_indexer(units); R = responses(P, rows); pos = {u: i for i, u in enumerate(units)}
    ce = control_cp10k(P, S["ctrl0"])
    elig_all = np.array([not UNNAMED.match(x) for x in genes]) & (np.nan_to_num(ce) >= MIN_CTRL)
    rec = []
    for p in use:
        a, b = parts[p]
        ex = S["excl"].get(p, set()) | S["excl"].get(a, set()) | S["excl"].get(b, set())
        idx = np.flatnonzero(elig_all & ~np.isin(genes, list(ex)))
        vA, vB = R["A"][pos[p]], R["B"][pos[p]]
        add = np.nan_to_num(R["full"][pos[a]]) + np.nan_to_num(R["full"][pos[b]])
        sa, sb = np.nan_to_num(R["full"][pos[a]]), np.nan_to_num(R["full"][pos[b]])
        top = np.argsort(-np.abs(np.nan_to_num(R["full"][pos[p]][idx])))[:200]; ti = idx[top]    # the pair's 200 most changed genes
        r = lambda x, y: float(np.corrcoef(np.nan_to_num(x[ti]), np.nan_to_num(y[ti]))[0, 1])  # noqa: E731
        hit = lambda pred, sign: len(topset(pred, idx, 10, sign) & topset(vB, idx, 10, sign)) / 10  # noqa: E731
        truth = topset(vB, idx, 10, 1) | topset(vB, idx, 10, -1)                                   # the pair's 20 true genes (half B)
        big = lambda v: set(idx[np.argsort(-np.abs(np.nan_to_num(v[idx])))[:200]].tolist())       # noqa: E731  200 most changed genes
        new = len(truth - big(sa) - big(sb)) / len(truth)                                          # true genes changed by neither single
        new_null = len(truth - big(vA)) / len(truth)                                               # same count against the pair's own half A
        rec.append(dict(pair=p, n_cells=pairs.at[p, "n_cells"], nchg=pairs.at[p, "nchg_A"], new_gene_share=new, new_gene_share_halfA=new_null,
                        r_halfA_vs_halfB=r(vA, vB), r_sum_vs_halfB=r(add, vB), r_stronger_single_vs_halfB=max(r(sa, vB), r(sb, vB)),
                        slope_halfB_on_sum=float(np.dot(add[ti], np.nan_to_num(vB[ti])) / np.dot(add[ti], add[ti])),
                        slope_halfB_on_halfA=float(np.dot(np.nan_to_num(vA[ti]), np.nan_to_num(vB[ti])) / np.dot(np.nan_to_num(vA[ti]), np.nan_to_num(vA[ti]))),
                        up_hit_halfA=hit(vA, 1), down_hit_halfA=hit(vA, -1), up_hit_sum=hit(add, 1), down_hit_sum=hit(add, -1),
                        up_hit_best_single=max(hit(sa, 1), hit(sb, 1)), down_hit_best_single=max(hit(sa, -1), hit(sb, -1))))
    A = pd.DataFrame(rec).set_index("pair"); A.to_csv(f"{OUT}/additivity.csv")
    print(f"\nadditivity, {len(A)} pairs where the pair and both singles pass (correlations over the pair's 200 most changed genes; "
          "hit = overlap with the 10 largest increases / decreases of half B among expressed named genes, target windows left out):")
    for c in A.columns[2:]:
        print(f"  {c:28s} median {A[c].median():.2f}  (25-75%: {A[c].quantile(.25):.2f} to {A[c].quantile(.75):.2f})")
    gap = A.r_halfA_vs_halfB - A.r_sum_vs_halfB
    print(f"  pairs where the sum is clearly worse than the pair's own replicate (r gap > 0.2): {int((gap > 0.2).sum())} of {len(A)}")
    s = A.slope_halfB_on_sum
    print(f"  size of the pair relative to the sum (slope): below 0.7 (weaker than the sum) {int((s < 0.7).sum())}, 0.7-1.3 {int(((s >= 0.7) & (s <= 1.3)).sum())}, above 1.3 (stronger) {int((s > 1.3).sum())}")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    open(f"{OUT}/distribution.txt", "w").write(buf.getvalue()); print(buf.getvalue())
