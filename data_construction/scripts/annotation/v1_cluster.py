"""Annotation v1, step 1: group the cells of one atlas by expression, without labels (docs/annotation_v1_plan.md).

  python -I scripts/annotation/v1_cluster.py <key> <atlas.h5ad> <label cols, comma> <out_dir> [threads]

Cells   = every healthy cell (disease 'normal', not prenatal) of the atlas. Donors are split at random (seed 0) into
          half A (the questions) and half B (references for the baselines). Half A is capped at 1,000,000 cells
          (uniform, seed 0); only brain (4.1M cells, 15.6 billion counts) exceeds it. Only the counts of the cells
          used (half A and the half-B reference sample) are read, block by block, so memory follows the cells used.
Levels  = Level 1: Leiden on all half-A cells. Level 2: Leiden again inside each Level-1 cluster, with the cluster's
          own variable genes, PCA and neighbour graph. Level 3: the same inside each Level-2 cluster.
          Each run: CP10k + log1p, 2,000 variable genes (seurat), scale (max 10), PCA 50, Harmony on the donor
          (harmonypy, 10 Harmony clusters, seed 0; skipped when the cells come from one donor), 15 neighbours,
          igraph Leiden (2 iterations, seed 0). Resolution 0.2 at Level 1, 0.5 at Levels 2 and 3. A cluster with
          fewer than 100 cells is not split again (its one child keeps all its cells, id <parent>.0).
          These settings are the same for every atlas and were never tuned on the labels. Harmony was added after
          the blood pilot without it put 31% of the Level-3 clusters under one donor (mostly monocytes split by
          donor). Harmony's default number of clusters (~cells/30) shattered subsets of ~1,800 cells into 17-48
          Leiden clusters; with 10 the counts stayed near the uncorrected ones and no cluster was donor-dominated
          (6 subsets; label-free check v1_harmony_check.py on the pilot without Harmony, 2026-12-01).
Labels  = only counted per cluster (comp.parquet) for scoring later; junk classes (doublets, unknown, ...) as "__junk__".
Writes  <out_dir>/cells.parquet   half-A cells: donor, the three cleaned labels, cluster id per level, Level-1 UMAP
        <out_dir>/profiles.npz    mean CP10k per cluster (all genes), the half-A mean, gene names
        <out_dir>/comp.parquet    cells per (level, cluster, label level, label)
        <out_dir>/refB.h5ad       half-B counts, up to 300 cells per finest label (seed 0), for the baselines
        <out_dir>/clusterA.h5ad   half-A counts, up to 300 cells per Level-3 cluster (seed 0), for cell-level baselines
        <out_dir>/meta.json       settings, donor split, counts per level, timing
"""
import json, os, sys, time
import anndata as ad, h5py, harmonypy, numpy as np, pandas as pd, scipy.sparse as sp
import scanpy as sc
from anndata.io import read_elem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v1_common import JUNK, clean_labels, healthy

key, path, levels, out = sys.argv[1:5]
levels = levels.split(",")
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 8
sc.settings.n_jobs = threads
RES = {1: 0.2, 2: 0.5, 3: 0.5}
MIN_SPLIT, N_HVG, N_PC, K_NN, PER_LABEL_B, PER_CLUSTER_A = 100, 2000, 50, 15, 300, 300
HARMONY_NCLUST = 10
MAX_A = 1_000_000
os.makedirs(out, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:7.0f} s]", *a, flush=True)

def sample_rows(rows, groups, per):
    """Up to `per` rows of each group (seed 0), sorted."""
    rng = np.random.default_rng(0)
    return np.sort(np.concatenate([rng.choice(rows[groups == g], size=min(per, (groups == g).sum()), replace=False)
                                   for g in pd.unique(groups)]))


def read_rows(g, need, block=50_000):
    """Rows `need` (sorted) of a CSR matrix stored in h5 group g, read block by block: float32 data, int32 indices."""
    if g.attrs.get("encoding-type") != "csr_matrix":
        return sp.csr_matrix(read_elem(g), dtype=np.float32)[need]
    indptr = g["indptr"][:]
    data, ind, lens = [], [], []
    for s in range(0, len(indptr) - 1, block):
        e = min(s + block, len(indptr) - 1)
        sel = need[(need >= s) & (need < e)] - s
        if not len(sel):
            continue
        n = np.diff(indptr[s:e + 1])
        keep = np.zeros(e - s, bool)
        keep[sel] = True
        m = np.repeat(keep, n)
        data.append(g["data"][indptr[s]:indptr[e]][m].astype(np.float32))
        ind.append(g["indices"][indptr[s]:indptr[e]][m].astype(np.int32))
        lens.append(n[keep])
    ptr = np.concatenate([[0], np.cumsum(np.concatenate(lens))]).astype(np.int64)
    return sp.csr_matrix((np.concatenate(data), np.concatenate(ind), ptr), shape=(len(need), g.attrs["shape"][1]))


# ---- read: cell table and gene names first, then only the counts of the cells used ----------------
with h5py.File(path, "r") as f:
    src = "raw" if "raw" in f and "X" in f["raw"] else ""
    var = read_elem(f[f"{src}/var" if src else "var"])
    obs = read_elem(f["obs"])
    genes = (var["feature_name"] if "feature_name" in var else pd.Series(var.index, index=var.index)).astype(str).to_numpy()

    ok = healthy(obs)
    lab = clean_labels(obs, levels).reset_index(drop=True)
    junk = (lab["L1"] == JUNK).to_numpy()
    donor = obs["donor_id"].astype(str).to_numpy()
    donors = np.array(sorted(set(donor[ok])))
    perm = np.random.default_rng(0).permutation(len(donors))
    half_a = set(donors[perm[: (len(donors) + 1) // 2]])
    in_a = ok & np.isin(donor, list(half_a))
    in_b = ok & ~np.isin(donor, list(half_a))
    A = np.flatnonzero(in_a)
    n_a_all = len(A)
    if n_a_all > MAX_A:                                  # memory cap (brain: 4.1M cells); uniform, seed 0
        A = np.sort(np.random.default_rng(0).choice(A, MAX_A, replace=False))
    B = np.flatnonzero(in_b)
    keepB = sample_rows(B, lab.iloc[B, -1].to_numpy(), PER_LABEL_B)
    need = np.union1d(A, keepB)
    X = read_rows(f[f"{src}/X" if src else "X"], need)
loc = lambda rows: np.searchsorted(need, rows)          # file row -> row of X
log(f"read {path}: {len(obs):,} cells in the file, {X.shape[0]:,} read x {X.shape[1]:,} genes from "
    f"{'raw.X' if src else 'X'}, nnz {X.nnz:,}")
probe = X.data[: 5_000_000]
if not np.all(probe == np.round(probe)):
    sys.exit("counts are not integers: stop (verify-counts rule)")
log(f"healthy {ok.sum():,} cells, {len(donors)} donors; half A {n_a_all:,} cells ({len(half_a)} donors)"
    + (f", {len(A):,} used (cap)" if len(A) < n_a_all else "")
    + f", half B {in_b.sum():,} cells; junk-labelled in A {junk[A].mean():.3f}")


# ---- one clustering run --------------------------------------------------------------------------
def leiden(rows, res, umap=False):
    C = X[loc(rows)]
    lib = np.asarray(C.sum(axis=1)).ravel()
    L = (sp.diags((1e4 / np.maximum(lib, 1)).astype(np.float32)) @ C).tocsr()
    L.data = np.log1p(L.data)
    b = ad.AnnData(L)
    sc.pp.highly_variable_genes(b, n_top_genes=N_HVG, flavor="seurat")
    b = b[:, b.var["highly_variable"].to_numpy()].copy()
    sc.pp.scale(b, max_value=10)
    sc.tl.pca(b, n_comps=min(N_PC, b.n_obs - 1, b.n_vars - 1), random_state=0)
    rep = "X_pca"
    if len(set(donor[rows])) > 1:                       # Harmony on the donor (harmonypy 2.x returns cells x dims)
        Z = np.asarray(harmonypy.run_harmony(b.obsm["X_pca"], pd.DataFrame({"donor": donor[rows]}), "donor",
                                             nclust=HARMONY_NCLUST, random_state=0, verbose=False).Z_corr)
        b.obsm["X_harmony"] = Z if Z.shape[0] == b.n_obs else Z.T
        rep = "X_harmony"
    sc.pp.neighbors(b, n_neighbors=K_NN, use_rep=rep, random_state=0)
    sc.tl.leiden(b, resolution=res, flavor="igraph", n_iterations=2, random_state=0)
    xy = None
    if umap:
        sc.tl.umap(b, random_state=0)
        xy = b.obsm["X_umap"]
    lab_ = b.obs["leiden"].astype(str).to_numpy()
    order = pd.Series(lab_).value_counts().index           # 0 = the largest cluster
    return pd.Series(lab_).map({c: i for i, c in enumerate(order)}).to_numpy(), xy


ids = {}
c1, xy = leiden(A, RES[1], umap=True)
ids[1] = np.array([f"c{c}" for c in c1], dtype=object)
log(f"Level 1: {len(set(ids[1]))} clusters")
runs = []
for j in (2, 3):
    ids[j] = np.empty(len(A), dtype=object)
    for parent in pd.Series(ids[j - 1]).value_counts().index:
        m = ids[j - 1] == parent
        n_sub = 1
        if m.sum() >= MIN_SPLIT:
            try:
                sub, _ = leiden(A[m], RES[j])
                n_sub = len(set(sub))
                ids[j][m] = [f"{parent}.{s}" for s in sub]
            except Exception as e:                           # recorded; the cluster then stays whole
                log(f"Level {j}: {parent} ({m.sum()} cells) not split: {e!r}")
                n_sub = 0
        if n_sub <= 1:
            ids[j][m] = f"{parent}.0"
        runs.append(dict(level=j, parent=parent, n_cells=int(m.sum()), n_children=max(n_sub, 1)))
    log(f"Level {j}: {len(set(ids[j]))} clusters")

# ---- outputs -------------------------------------------------------------------------------------
cells = pd.DataFrame({"cell": obs.index[A].astype(str), "donor": donor[A],
                      **{f"label_L{i + 1}": lab.iloc[A, i].to_numpy() for i in range(len(levels))},
                      **{f"cluster_L{j}": ids[j].astype(str) for j in (1, 2, 3)},
                      "umap1": xy[:, 0], "umap2": xy[:, 1]})
cells.to_parquet(f"{out}/cells.parquet")

XA = X[loc(A)]
lib = np.asarray(XA.sum(axis=1)).ravel()
CP = (sp.diags((1e4 / np.maximum(lib, 1)).astype(np.float32)) @ XA).tocsr()
del XA
names, rows_ = [], []
for j in (1, 2, 3):
    for c in sorted(set(ids[j])):
        names.append(c)
        rows_.append(np.flatnonzero(ids[j] == c))
M = sp.csr_matrix((np.concatenate([np.full(len(r), 1.0 / len(r), np.float32) for r in rows_]),
                   (np.concatenate([np.full(len(r), i) for i, r in enumerate(rows_)]), np.concatenate(rows_))),
                  shape=(len(rows_), len(A)))
prof = np.asarray((M @ CP).todense(), dtype=np.float32)
np.savez_compressed(f"{out}/profiles.npz", clusters=np.array(names), n_cells=np.array([len(r) for r in rows_]),
                    profiles=prof, sample_mean=np.asarray(CP.mean(axis=0)).ravel().astype(np.float32), genes=genes)

comp = []
for j in (1, 2, 3):
    for i in range(len(levels)):
        t = cells.groupby([f"cluster_L{j}", f"label_L{i + 1}"]).size().reset_index(name="n")
        t.columns = ["cluster", "label", "n"]
        comp.append(t.assign(level=j, label_level=i + 1))
pd.concat(comp)[["level", "cluster", "label_level", "label", "n"]].to_parquet(f"{out}/comp.parquet")


def save_counts(keep, fname, extra):
    o = pd.DataFrame({"donor": donor[keep], **{f"label_L{i + 1}": lab.iloc[keep, i].to_numpy() for i in range(len(levels))}},
                     index=obs.index[keep].astype(str))
    for k_, v in extra(keep).items():
        o[k_] = v
    ad.AnnData(X[loc(keep)], obs=o, var=pd.DataFrame({"feature_name": genes}, index=var.index.astype(str))).write_h5ad(
        f"{out}/{fname}", compression="gzip")
    return len(keep)


nB = save_counts(keepB, "refB.h5ad", lambda k: {})
pos = {r: i for i, r in enumerate(A)}
nA = save_counts(sample_rows(A, ids[3], PER_CLUSTER_A), "clusterA.h5ad",
                 lambda k: {f"cluster_L{j}": ids[j][[pos[r] for r in k]].astype(str) for j in (1, 2, 3)})

meta = dict(key=key, file=os.path.basename(path), counts_from="raw.X" if src else "X", label_columns=levels,
            settings=dict(resolution=RES, min_split=MIN_SPLIT, n_hvg=N_HVG, n_pcs=N_PC, k=K_NN, seed=0,
                          harmony=f"donor, nclust {HARMONY_NCLUST}",
                          leiden="igraph, 2 iterations", hvg="seurat"),
            n_cells_file=int(X.shape[0]), n_healthy=int(ok.sum()), donors=dict(A=sorted(half_a), B=sorted(set(donors) - half_a)),
            n_cells_A_all=int(n_a_all), n_cells_A=int(len(A)), max_cells_A=MAX_A, n_cells_B=int(in_b.sum()), junk_share_A=float(junk[A].mean()),
            n_clusters={j: int(len(set(ids[j]))) for j in (1, 2, 3)}, splits=runs, n_refB=nB, n_clusterA=nA,
            seconds=round(time.time() - t0))
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1, default=str)
log("done", meta["n_clusters"])
