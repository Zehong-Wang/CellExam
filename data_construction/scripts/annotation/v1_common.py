"""Shared rules of annotation v1 (docs/annotation_v1_plan.md): healthy cells, label cleaning, the label tree, chains."""
import re
import pandas as pd

MISSING = {"none", "nan", "na", "n/a", "unknown", "unassigned", "", "not applicable", "unannotated", "see_lv4_explore"}
SKIP = re.compile(r"doublet|stripped|unknown|unassigned|low.?quality|debris", re.I)
PRENATAL = r"fetal|embryo|Carnegie|post-fertilization|gestation|prenatal"
JUNK = "__junk__"
MIN_Q = 50                     # valid cells a cluster needs to be a question


def healthy(df):
    """Disease recorded as 'normal' and not a prenatal sample."""
    return ((df["disease"].astype(str) == "normal")
            & ~df["development_stage"].astype(str).str.contains(PRENATAL, case=False)).to_numpy()


def clean_labels(df, levels):
    """L1..Lk as strings; a missing deeper level keeps the label above; junk classes become JUNK at every level."""
    lv = pd.DataFrame({f"L{i + 1}": df[c].astype(str).to_numpy() for i, c in enumerate(levels)}, index=df.index)
    for i in range(1, lv.shape[1]):
        m = lv.iloc[:, i].str.lower().isin(MISSING).to_numpy()
        lv.iloc[m, i] = lv.iloc[m, i - 1].to_numpy()
    junk = lv["L1"].str.lower().isin(MISSING).to_numpy()
    for c in lv.columns:
        junk |= lv[c].str.contains(SKIP).to_numpy()
    lv.loc[junk, :] = JUNK
    return lv


def label_tree(obs_path, levels):
    """Level-1 labels and the children of every label, from all healthy cells of the atlas."""
    full = pd.read_parquet(obs_path, columns=levels + ["disease", "development_stage"])
    lv = clean_labels(full[healthy(full)], levels)
    lv = lv[lv["L1"] != JUNK]
    children = {}
    for j in range(2, len(levels) + 1):
        for p, g in lv.groupby(f"L{j - 1}"):
            children[(j, p)] = sorted(set(g[f"L{j}"]) - {p})
    return sorted(set(lv["L1"])), children, lv


def shares(cells, levels=(1, 2, 3)):
    """{(level, cluster): {label: share of the cluster's valid cells}} and {(level, cluster): n valid cells}.
    Valid = not junk and, below Level 1, resolved below the level above."""
    share, nvalid = {}, {}
    for j in levels:
        lab = cells[f"label_L{j}"]
        ok = lab != JUNK
        if j > 1:
            ok &= lab != cells[f"label_L{j - 1}"]
        for g, t in cells[ok].groupby(f"cluster_L{j}"):
            vc = t[f"label_L{j}"].value_counts()
            share[(j, g)] = (vc / vc.sum()).to_dict()
            nvalid[(j, g)] = int(vc.sum())
        for g in cells[f"cluster_L{j}"].unique():
            nvalid.setdefault((j, g), 0)
    return share, nvalid


def shown_genes(P, g, k=30):
    """Indices and folds of the k genes most raised in cluster g over the half-A mean (symbols only): the prompt's list.
    P = np.load(profiles.npz)."""
    return top_genes(P["profiles"][list(P["clusters"]).index(g)], P, k)


def top_genes(v, P, k=30):
    """Indices and folds of the k named genes most raised in mean CP10k profile v over the half-A mean."""
    import numpy as np
    genes = P["genes"].astype(str)
    named = ~pd.Index(genes).str.match(r"^(ENSG|LINC|LOC)\d|^[A-Z]{1,2}\d{5,}\.\d")
    fold = np.where(named, (v + 1) / (P["sample_mean"] + 1), 0)
    idx = np.argsort(-fold)[:k]
    return idx, fold[idx]


def options(top, children, j, prev):
    """Options at level j after the answer `prev` one level up (none: the chain stops)."""
    return top if j == 1 else children.get((j, prev), [])


def parent(g):                  # c3.1.2 -> c3.1
    return ".".join(g.split(".")[:-1])


def ancestors(g):               # c3.1.2 -> [c3, c3.1, c3.1.2]
    p = g.split(".")
    return [".".join(p[: k + 1]) for k in range(len(p))]
