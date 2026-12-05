"""Shared helpers of the perturbation benchmark v0 (forward: which genes change; inverse: which perturbation).

Responses are pseudobulk, as in the annotation benchmark: mean counts per 10,000 (CP10k, linear) of a perturbation's
cells against the mean of its control cells, log2((m + 1) / (m_ctrl + 1)) with a pseudocount of 1 CP10k. Halves are
the pipeline's split 0 (half A / half B, by 10x channel or plate); controls follow the pipeline's rule (CRISPRi: the
control unit of the same half; sci-Plex 3: the pooled control cells of the same plates, matched_controls). 'full' =
both halves together (unit means and control means weighted by cell numbers).
"""
import os, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # release/data_construction
sys.path.insert(0, ROOT)
from vcbench import perturb, pools

DATA = os.environ["VCB_DATA"]     # as vcbench.DATA_DIR
PIPE = f"{DATA}/pipeline"
OUT = f"{DATA}/perturb_v0"
PSEUDO = 1.0                                   # CP10k pseudocount of the log2 fold change (as the annotation fold lists)
CRISPRI = ["replogle_k562_essential", "replogle_rpe1", "nadig2024_jurkat_essential", "nadig2024_hepg2_essential"]
SCIPLEX = "srivatsan2020_sciplex3"
LINE_OF = {"replogle_k562_essential": "K562", "replogle_rpe1": "RPE1", "nadig2024_jurkat_essential": "Jurkat",
           "nadig2024_hepg2_essential": "HepG2"}
UNNAMED = re.compile(r"^(ENSG|LINC|LOC)\d|^[A-Z]{1,2}\d{5,}\.\d|^MT-")


def load(d):
    cfg = perturb.load_config(f"{ROOT}/datasets/{d}.yaml")
    P = pools.load(f"{PIPE}/{d}")
    return cfg, P


def _half(P, h, rows):
    """Unit mean, n and control mean, n (linear CP10k) of `rows` in half h of split 0, by the pipeline's control rule."""
    m = np.asarray(P["lin_half_mean"][0, h][rows], float)
    n = np.asarray(P["half_n"][0, h])[rows].astype(float)
    if "pair_n" in P:
        mc, _, nc, _ = perturb.matched_controls(P, 0, h, rows, "lin_")
    else:
        ctrl = P["ctrl_of"][rows]
        mc = np.asarray(P["lin_half_mean"][0, h][ctrl], float)
        nc = np.asarray(P["half_n"][0, h])[ctrl].astype(float)
    return m, n, mc, nc


def responses(P, rows):
    """log2 fold changes (rows x readout genes) in half A, half B and both halves together ('full')."""
    rows = np.asarray(rows, int)
    mA, nA, cA, ncA = _half(P, 0, rows)
    mB, nB, cB, ncB = _half(P, 1, rows)
    lf = lambda m, c: np.log2((m + PSEUDO) / (c + PSEUDO))                     # noqa: E731
    w = lambda a, na, b, nb: (a * na[:, None] + b * nb[:, None]) / (na + nb)[:, None]   # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"A": lf(mA, cA), "B": lf(mB, cB), "full": lf(w(mA, nA, mB, nB), w(cA, ncA, cB, ncB)),
                "nA": nA, "nB": nB}


def control_cp10k(P, ctrl_unit):
    """Mean CP10k of all cells of a control unit (both halves of split 0)."""
    i = P["units"].index.get_loc(ctrl_unit)
    m = [np.asarray(P["lin_half_mean"][0, h][i], float) for h in (0, 1)]
    n = [float(P["half_n"][0, h][i]) for h in (0, 1)]
    return (m[0] * n[0] + m[1] * n[1]) / (n[0] + n[1])


def top_k(values, genes, k=20):
    """The k genes with the largest |value| (NaN last), as [(gene, value)], strongest first."""
    v = np.nan_to_num(np.asarray(values, float), nan=0.0)
    o = np.argsort(-np.abs(v), kind="stable")[:k]
    return [(genes[i], float(values[i])) for i in o]


def ndcg(pred, rel, k=20):
    """NDCG@k: pred = predicted genes in order; rel = dict gene -> relevance (|log2FC| of the truth); unknown -> 0."""
    gains = [rel.get(g, 0.0) for g in pred[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else np.nan
