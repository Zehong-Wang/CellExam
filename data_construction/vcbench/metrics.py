"""Metrics and standard errors.

Per-item metrics (reciprocal_ranks, topk_hits, paired differences) return arrays, so the SE
can be taken over independent units; non-decomposable metrics (AUROC, balanced accuracy)
get their SE from jackknife_se over units.
"""
import numpy as np
from scipy import stats


# ---- classification -------------------------------------------------------------

def balanced_accuracy(y_true, y_pred):
    """Mean recall over the classes present in y_true (any other prediction counts as wrong)."""
    t, p = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    return float(np.mean([np.mean(p[t == c] == c) for c in sorted(set(t.tolist()), key=str)]))


def macro_f1(y_true, y_pred, labels=None):
    """Mean F1 over `labels` (default: classes in y_true); a label absent from both is skipped."""
    t, p = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    labels = sorted(set(t.tolist()), key=str) if labels is None else labels
    f1 = []
    for c in labels:
        tp, fp, fn = np.sum((p == c) & (t == c)), np.sum((p == c) & (t != c)), np.sum((p != c) & (t == c))
        if tp + fp + fn:
            f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else np.nan


def weighted_kappa(y_true, y_pred, levels=range(-2, 3)):
    """Quadratic-weighted Cohen's kappa of ordinal levels (default -2 .. 2); rows with a non-finite value are left
    out. A constant prediction scores 0; NaN without rows or when no disagreement is possible."""
    lv = np.asarray(list(levels), float)
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    m = np.isfinite(y) & np.isfinite(p)
    if not m.any():
        return np.nan
    O = np.zeros((len(lv), len(lv)))
    np.add.at(O, (np.searchsorted(lv, y[m]), np.searchsorted(lv, p[m])), 1.0)
    O /= O.sum()
    W = np.subtract.outer(lv, lv) ** 2
    den = float((W * np.outer(O.sum(1), O.sum(0))).sum())
    return 1 - float((W * O).sum()) / den if den > 0 else np.nan


def auroc(y_true, scores):
    """Mann-Whitney AUROC with ties counted 1/2; NaN if a class is missing."""
    y, s = np.asarray(y_true, dtype=bool), np.asarray(scores, dtype=float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_gene_auroc(y_true, scores, mask=None):
    """Macro AUROC over the columns (genes) of items x genes arrays.

    mask=False entries are ignored (e.g. a perturbation's own target gene); genes lacking
    both classes are skipped. Returns (macro mean, per-gene array with NaN for skipped genes).
    """
    Y, S = np.asarray(y_true, dtype=bool), np.asarray(scores, dtype=float)
    M = np.ones_like(Y) if mask is None else np.asarray(mask, dtype=bool)
    per = np.array([auroc(Y[M[:, j], j], S[M[:, j], j]) for j in range(Y.shape[1])])
    return (float(np.nanmean(per)) if np.isfinite(per).any() else np.nan), per


def positive_rate(pred):
    """Fraction of predictions that are positive / non-zero (compare with the true base rate)."""
    return float(np.mean(np.asarray(pred, dtype=float) != 0))


def sd_ratio(pred, truth):
    """SD of predictions / SD of truth (dispersion check: report it next to any win)."""
    sd = np.std(np.asarray(truth, dtype=float))
    return float(np.std(np.asarray(pred, dtype=float)) / sd) if sd > 0 else np.nan


# ---- correlation ------------------------------------------------------------------

def pearson(x, y):
    """Pearson r; NaN if either input is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xc, yc = x - x.mean(), y - y.mean()
    d = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    return float((xc * yc).sum() / d) if d > 0 else np.nan


def spearman(x, y):
    """Spearman rho (Pearson on average ranks); NaN if either input is constant."""
    return pearson(stats.rankdata(x), stats.rankdata(y))


def kendall_tau_b(x, y):
    """Kendall tau-b (tie-corrected); NaN if either input is constant."""
    if len(set(np.asarray(x).tolist())) < 2 or len(set(np.asarray(y).tolist())) < 2:
        return np.nan
    return float(stats.kendalltau(x, y, variant="b").statistic)


# ---- ranking / sets -------------------------------------------------------------

def reciprocal_ranks(rankings, truths):
    """Per item: 1 / (1-based position of the truth in the ranking); 0 if absent or ranking is None."""
    return np.array([1.0 / (list(r).index(t) + 1) if r is not None and t in list(r) else 0.0
                     for r, t in zip(rankings, truths)])


def mrr(rankings, truths):
    return float(reciprocal_ranks(rankings, truths).mean())


def topk_hits(rankings, truths, k):
    """Per item: 1 if the truth is among the first k of the ranking, else 0."""
    return np.array([float(r is not None and t in list(r)[:k]) for r, t in zip(rankings, truths)])


def topk_accuracy(rankings, truths, k):
    return float(topk_hits(rankings, truths, k).mean())


def ndcg_at_k(ranking, gains, k):
    """NDCG@k with linear gains: `gains` maps id -> relevance (missing = 0); repeated ids
    count once; NaN if nothing is relevant."""
    ranking = list(dict.fromkeys(ranking))[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = sum(gains.get(x, 0.0) * disc[i] for i, x in enumerate(ranking))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g * disc[i] for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else np.nan


def jaccard(a, b):
    """|a & b| / |a | b|; 1.0 when both sets are empty."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


# ---- standard errors -------------------------------------------------------------

def mean_se(x):
    """(mean, SE of the mean) treating each value as independent."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def unit_means(values, units):
    """(unit ids, mean of the values within each unit) -- e.g. average templates x seeds per unit."""
    ids, inv = np.unique(np.asarray(units), return_inverse=True)
    x = np.asarray(values, dtype=float)
    return ids, np.bincount(inv, weights=x) / np.bincount(inv)


def unit_mean_se(values, units):
    """Primary SE (design 8.1): average within each unit, then (mean, SE) over the unit means."""
    return mean_se(unit_means(values, units)[1])


def cluster_mean_se(values, units):
    """Item-level mean with cluster-robust SE (CR1: G/(G-1) correction). With equal-sized
    units it equals unit_mean_se."""
    x = np.asarray(values, dtype=float)
    _, inv = np.unique(np.asarray(units), return_inverse=True)
    G, m = inv.max() + 1, x.mean()
    s = np.bincount(inv, weights=x - m)
    return float(m), float(np.sqrt(G / (G - 1) * np.sum(s ** 2)) / len(x))


def jackknife_se(stat, units, *arrays):
    """Leave-one-unit-out jackknife SE of stat(*arrays); arrays share their first axis with units.
    For a paired difference of a non-decomposable metric pass e.g.
    stat = lambda y, a, b: auroc(y, a) - auroc(y, b). stat may return a vector (one SE each).
    2-D units (items x m labels, e.g. both genes of a double, a single repeated twice): each
    replicate leaves out every item carrying that unit in any column (leave-one-gene-out)."""
    U = np.asarray(units)
    U = U.reshape(len(U), -1)
    arrays = [np.asarray(a) for a in arrays]
    ids = np.unique(U)
    th = np.array([stat(*(a[~(U == g).any(axis=1)] for a in arrays)) for g in ids], dtype=float)
    G = len(ids)
    se = np.sqrt((G - 1) / G * np.sum((th - th.mean(axis=0)) ** 2, axis=0))
    return float(se) if se.ndim == 0 else se


def paired_diff(a, b, units=None):
    """(mean of a - b, SE) for per-item scores of two systems on the same items; with `units`,
    items are averaged within each unit first."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return mean_se(d) if units is None else unit_mean_se(d, units)
