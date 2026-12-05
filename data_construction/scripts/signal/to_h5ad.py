"""Immune Dictionary export (inspect_seurat.R, one folder per cell type) -> idict.h5ad + pseudobulk counts per
cell type x sample x replicate mouse.

  python -I to_h5ad.py <export folder> <h5ad out> <pseudobulk out .npz>

The pseudobulk file holds, for every (celltype, sample, rep) group with cells: the summed counts over all genes
(float32), the number of cells and the group keys; the ruler and the questions are built from it.
"""
import os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad

d, h5, pb = sys.argv[1:4]
parts = []
for ct in sorted(os.listdir(d)):
    f = f"{d}/{ct}"
    genes = open(f"{f}/genes.txt").read().splitlines(); cells = open(f"{f}/cells.txt").read().splitlines()
    i, p, x = (np.fromfile(f"{f}/{n}.bin", dtype=t) for n, t in (("i", np.int32), ("p", np.int32), ("x", np.float32)))
    X = sp.csc_matrix((x, i, p), shape=(len(genes), len(cells))).T.tocsr()
    meta = pd.read_csv(f"{f}/meta.csv", index_col=0).loc[cells]
    meta["celltype_file"] = ct                                  # the file's cell type; the authors' column is kept too
    parts.append(ad.AnnData(X=X, obs=meta, var=pd.DataFrame(index=genes)))
    print(f"{ct}: {len(cells)} cells, {len(genes)} genes, celltype column {sorted(meta.get('celltype', pd.Series(['-'])).astype(str).unique())[:5]}", flush=True)
same = all(list(a.var_names) == list(parts[0].var_names) for a in parts)
a = ad.concat(parts, join="outer", index_unique="-", merge="same")
a.X = a.X.tocsr().astype(np.float32)
print(a, "| same genes in every file:", same, flush=True)
a.write_h5ad(h5, compression="gzip")

keys = ["celltype_file", "sample", "rep"]
assert all(k in a.obs.columns for k in keys), f"metadata lacks sample / rep: {list(a.obs.columns)}"
g = a.obs[keys].astype(str).agg("|".join, axis=1).to_numpy()
codes, groups = pd.factorize(g, sort=True)
G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))), shape=(len(groups), len(codes)))
S = (G @ a.X).toarray().astype(np.float32)
np.savez_compressed(pb, counts=S, n_cells=np.bincount(codes), groups=np.array(groups, dtype=str), genes=np.array(a.var_names, dtype=str))
print(f"pseudobulk: {len(groups)} groups x {a.n_vars} genes -> {pb}")
