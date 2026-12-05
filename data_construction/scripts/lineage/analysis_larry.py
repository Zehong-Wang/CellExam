"""Cached analysis of LARRY in vitro for notebooks/lineage.ipynb (loads the 130,887-cell file once).

  python -I scripts/lineage/analysis_larry.py      -> benchmark/lineage_v0/analysis/

Writes
  cells.parquet      every cell: day, starting population, annotation, well, library, SPRING x / y, clone (-1 = none)
  clones.parquet     every clone: cells per day, undifferentiated day-2 cells, differentiated day-4/6 cells per fate,
                     dominant fate and its share
  coupling.json      fate x fate: clones holding both fates (day 4/6, >= 1 cell each; clones with >= 3 differentiated
                     late cells), expected count if fates were spread over clones independently, log2 observed / expected
  sisters.json       distance between sister cells (same clone, both undifferentiated at day 2) vs random pairs of
                     undifferentiated day-2 cells (same library / any library), in 50 principal components
  pcs_day2.npz       50 principal components of every undifferentiated day-2 cell (+ cell index, clone) for the rulers
The matrix is the authors' depth-normalised counts (every cell sums to 2,878.75): no step here needs raw counts.
"""
import json, os
import anndata as ad, numpy as np, pandas as pd, scanpy as sc

H5 = os.environ["VCB_DATA"] + "/downloads/larry_gse140802/larry_invitro.h5ad"
OUT = os.environ["VCB_OUT"] + "/lineage_v0/analysis"; os.makedirs(OUT, exist_ok=True)
FATES = ["Neutrophil", "Monocyte", "Baso", "Mast", "Meg", "Erythroid", "Eos", "Lymphoid", "Ccr7_DC", "pDC"]
MIN_LATE = 3

a = ad.read_h5ad(H5)
o = a.obs.copy(); o["type"] = o.type.astype(str); o["population"] = o.population.astype(str); o["library"] = o.library.astype(str)
o.reset_index(names="cell").to_parquet(f"{OUT}/cells.parquet")

# ---- clones
c = o[o.clone >= 0]
per_day = pd.crosstab(c.clone, c.day).rename(columns=lambda d: f"cells_d{int(d)}")
und2 = c[(c.day == 2) & (c.type == "Undifferentiated")].groupby("clone").size().rename("und_d2")
late = c[(c.day > 2) & (c.type != "Undifferentiated")]
comp = pd.crosstab(late.clone, late.type).reindex(columns=FATES, fill_value=0)
CL = per_day.join(und2, how="left").join(comp, how="left").fillna(0).astype(int)
CL["late_diff"] = CL[FATES].sum(1)
CL["late_und"] = c[(c.day > 2) & (c.type == "Undifferentiated")].groupby("clone").size().reindex(CL.index).fillna(0).astype(int)
CL["dominant"] = np.where(CL.late_diff > 0, CL[FATES].idxmax(1), "")
CL["dominant_share"] = np.where(CL.late_diff > 0, CL[FATES].max(1) / CL.late_diff.clip(lower=1), np.nan)
CL["n_fates"] = (CL[FATES] > 0).sum(1)
CL["tied_top"] = (CL[FATES].eq(CL[FATES].max(1), axis=0) & (CL[FATES] > 0)).sum(1) > 1
CL.reset_index().to_parquet(f"{OUT}/clones.parquet")
print(f"clones {len(CL)}; with undifferentiated day-2 cells {int((CL.und_d2 > 0).sum())}; with >= {MIN_LATE} differentiated late cells "
      f"{int((CL.late_diff >= MIN_LATE).sum())}; both {int(((CL.und_d2 > 0) & (CL.late_diff >= MIN_LATE)).sum())}", flush=True)

# ---- fate coupling (clones with >= MIN_LATE differentiated late cells)
P = (CL.loc[CL.late_diff >= MIN_LATE, FATES] > 0).astype(int)
obs_ = P.T @ P; n = len(P); f = P.mean(0)
exp_ = pd.DataFrame(np.outer(f, f) * n, index=FATES, columns=FATES)
json.dump({"fates": FATES, "clones": n, "observed": obs_.values.tolist(), "expected": exp_.values.tolist(),
           "clones_with_fate": P.sum(0).astype(int).tolist()}, open(f"{OUT}/coupling.json", "w"), indent=1)

# ---- undifferentiated day-2 cells: 50 PCs (log1p of the normalised counts, 2,000 variable genes)
m2 = ((o.day == 2) & (o.type == "Undifferentiated")).to_numpy()
b = a[m2].copy(); sc.pp.log1p(b)
sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat")
b = b[:, b.var.highly_variable].copy(); sc.pp.scale(b, max_value=10); sc.tl.pca(b, n_comps=50, random_state=0)
Z = b.obsm["X_pca"]; cl2 = o.clone.to_numpy()[m2]; lib2 = o.library.to_numpy()[m2]
np.savez_compressed(f"{OUT}/pcs_day2.npz", pcs=Z.astype(np.float32), cell=np.flatnonzero(m2), clone=cl2, library=lib2.astype(str))

# ---- sister cells vs random pairs (undifferentiated day-2 cells)
rng = np.random.default_rng(0)
sis = []
for k, idx in pd.Series(np.arange(len(cl2))[cl2 >= 0]).groupby(cl2[cl2 >= 0]).groups.items():
    idx = np.asarray(list(idx))
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            sis.append((idx[i], idx[j]))
sis = np.array(sis); d = lambda p: np.linalg.norm(Z[p[:, 0]] - Z[p[:, 1]], axis=1)        # noqa: E731
d_sis = d(sis)
r1 = rng.integers(0, len(Z), (20000, 2)); r1 = r1[r1[:, 0] != r1[:, 1]]
same_lib = []
for _ in range(60000):
    i = rng.integers(len(Z)); js = np.flatnonzero(lib2 == lib2[i]); j = js[rng.integers(len(js))]
    if j != i:
        same_lib.append((i, j))
    if len(same_lib) >= 20000:
        break
d_rand, d_lib = d(r1), d(np.array(same_lib))
sis_lib = float(np.mean(lib2[sis[:, 0]] == lib2[sis[:, 1]]))
json.dump({"sister_pairs": int(len(sis)), "sister_pairs_same_library": sis_lib, "median_sister": float(np.median(d_sis)),
           "median_random": float(np.median(d_rand)), "median_random_same_library": float(np.median(d_lib)),
           "share_sister_closer_than_random_median": float(np.mean(d_sis < np.median(d_rand))),
           "quantiles": {k: np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() for k, v in
                         (("sister", d_sis), ("random", d_rand), ("random_same_library", d_lib))}},
          open(f"{OUT}/sisters.json", "w"), indent=1)
print(f"sisters: {len(sis)} pairs, median distance {np.median(d_sis):.2f} vs random {np.median(d_rand):.2f} "
      f"(same library {np.median(d_lib):.2f})", flush=True)
print("wrote", OUT)
