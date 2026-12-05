"""Cached analysis of the CellTag reprogramming time course (Biddy et al., Nature 2018) for notebooks/lineage.ipynb.

  python -I scripts/lineage/analysis_reprog.py      -> benchmark/lineage_v0/analysis/reprog_*

Data: CellRank's copy of the dataset (figshare file 25503773), mouse embryonic fibroblasts reprogrammed towards induced
endoderm progenitors (iEPs) with Hnf4a + Foxa1; raw integer counts; days 0-28 in two time courses; CellTag clone ids from
three tagging rounds (day 0, day 3, day 13).
Units (one per independent lineage): a day-0 clone, or a day-3 sub-clone whose day-0 parent is not itself a unit
(parent = the day-0 tag most of its doubly tagged cells carry). Early cells = days 0-9 and not yet typed iEP; late cells
= days 15-28 with a cell type (iEP, Fibroblast, Ambiguous). A unit needs >= 1 early cell and >= 3 typed late cells.
Writes reprog_cells.parquet, reprog_units.parquet (per unit: family, early cells per day, late composition, iEP share),
reprog_clones.parquet (clone sizes per tagging round), reprog_sisters.json, reprog_pcs_early.npz, reprog_hvg.npy.
"""
import json, os
import anndata as ad, numpy as np, pandas as pd, scanpy as sc

H5 = os.environ["VCB_DATA"] + "/downloads/morris_reprogramming/morris_reprogramming.h5ad"
OUT = os.environ["VCB_OUT"] + "/lineage_v0/analysis"; os.makedirs(OUT, exist_ok=True)
EARLY_MAX, LATE_MIN, MIN_LATE = 9, 15, 3

a = ad.read_h5ad(H5)
o = pd.DataFrame(index=a.obs_names)
o["day"] = pd.to_numeric(a.obs.reprogramming_day.astype(str), errors="coerce").to_numpy()
o["tc"] = a.obs.timecourse.astype(str).to_numpy(); o["type"] = a.obs.cell_type.astype(str).to_numpy()
o["reprogramming"] = a.obs.reprogramming.astype(str).to_numpy()
t = np.asarray(a.obsm["X_tsne"]); o["x"], o["y"] = t[:, 0], t[:, 1]
for r in ("D0", "D3", "D13"):
    v = a.obs[f"CellTag{r}_85k"]
    o[r.lower()] = np.where(v.notna(), r + "_" + o.tc + "_" + v.fillna(-1).astype(int).astype(str), "")
o["n_counts"] = np.asarray(a.X.sum(1)).ravel()
o.reset_index(names="cell").to_parquet(f"{OUT}/reprog_cells.parquet")
print(f"{len(o):,} cells; with a day {int(o.day.notna().sum()):,}; typed {int((o.type != 'nan').sum()):,}", flush=True)

# ---- clone sizes per tagging round
rows = []
for r in ("d0", "d3", "d13"):
    g = o[o[r] != ""].groupby(r)
    rows += [dict(round=r.upper(), clone=k, cells=len(v), days=",".join(str(int(d)) for d in sorted(v.day.dropna().unique()))) for k, v in g]
pd.DataFrame(rows).to_parquet(f"{OUT}/reprog_clones.parquet")

# ---- units
both = o[(o.d0 != "") & (o.d3 != "")]
parent = both.groupby("d3").d0.agg(lambda s: s.mode().iloc[0])
early_m = (o.day <= EARLY_MAX) & (o.type != "iEP"); late_m = (o.day >= LATE_MIN) & o.type.isin(["iEP", "Fibroblast", "Ambiguous"])


def unit_table(col):
    c = o[o[col] != ""]
    comp = pd.crosstab(c[late_m.loc[c.index]][col], c[late_m.loc[c.index]].type).reindex(columns=["iEP", "Fibroblast", "Ambiguous"], fill_value=0)
    e = c[early_m.loc[c.index]].groupby(col)
    ed = pd.crosstab(c[early_m.loc[c.index]][col], c[early_m.loc[c.index]].day.astype(int)).add_prefix("early_d")
    ok = comp.index[comp.sum(1) >= MIN_LATE].intersection(ed.index)
    T = comp.loc[ok].join(ed.loc[ok]).fillna(0).astype(int); T["round"] = col.upper()
    return T


U0, U3 = unit_table("d0"), unit_table("d3")
U3["parent"] = [parent.get(u, "") for u in U3.index]; U0["parent"] = ""
nested = U3.parent.isin(U0.index)
U = pd.concat([U0, U3[~nested]]).fillna(0)
for c in [c for c in U.columns if c.startswith("early_d")]:
    U[c] = U[c].astype(int)
U["family"] = [u if r == "D0" or not p else p for u, r, p in zip(U.index, U["round"], U.parent)]
U["late"] = U[["iEP", "Fibroblast", "Ambiguous"]].sum(1); U["iep_share"] = U.iEP / U.late
U["early"] = U[[c for c in U.columns if c.startswith("early_d")]].sum(1)
U["last_early_day"] = [max(int(c[7:]) for c in U.columns if c.startswith("early_d") and r[c] > 0) for _, r in U.iterrows()]
U["outcome"] = np.where(U.iep_share > 0.5, "reprogrammed", np.where(U.iep_share < 0.5, "not reprogrammed", "tie"))
U.index.name = "unit"; U.reset_index().to_parquet(f"{OUT}/reprog_units.parquet")
print(f"units: day-0 clones {len(U0)}, day-3 sub-clones {len(U3)} (nested in a day-0 unit and dropped: {int(nested.sum())}); kept {len(U)}; "
      f"outcome " + ", ".join(f"{k} {v}" for k, v in U.outcome.value_counts().items()), flush=True)

# ---- early cells: 2,000 variable genes and 50 PCs (log CP10k)
em = early_m.to_numpy() & o.day.notna().to_numpy()
b = a[em].copy(); sc.pp.normalize_total(b, target_sum=1e4); sc.pp.log1p(b)
sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat"); hvg = b.var.highly_variable.to_numpy()
np.save(f"{OUT}/reprog_hvg.npy", hvg)
b = b[:, hvg].copy(); sc.pp.scale(b, max_value=10); sc.tl.pca(b, n_comps=50, random_state=0)
Z = b.obsm["X_pca"]; idx = np.flatnonzero(em)
np.savez_compressed(f"{OUT}/reprog_pcs_early.npz", pcs=Z.astype(np.float32), cell=idx)

# ---- sister cells: early cells of one unit on the same day vs random early cells of the same day and time course
unit_of = {}
for u, r in zip(U.index, U["round"]):
    col = r.lower()
    for i in np.flatnonzero((o[col] == u).to_numpy() & em):
        unit_of.setdefault(i, u)
pos = {c: k for k, c in enumerate(idx)}; day_e = o.day.to_numpy()[idx]; tc_e = o.tc.to_numpy()[idx]
pairs = []
by = pd.Series({i: u for i, u in unit_of.items()})
for u, cells in by.groupby(by).groups.items():
    cells = list(cells)
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            if day_e[pos[cells[i]]] == day_e[pos[cells[j]]]:
                pairs.append((pos[cells[i]], pos[cells[j]]))
pairs = np.array(pairs); rng = np.random.default_rng(0)
d = lambda p: np.linalg.norm(Z[p[:, 0]] - Z[p[:, 1]], axis=1)                       # noqa: E731
rand = []
for i, j in pairs:
    cand = np.flatnonzero((day_e == day_e[i]) & (tc_e == tc_e[i])); rand.append((i, cand[rng.integers(len(cand))]))
rand = np.array(rand)
ds, dr = d(pairs), d(rand)
json.dump({"pairs": int(len(pairs)), "median_sister": float(np.median(ds)), "median_random_same_day": float(np.median(dr)),
           "share_closer": float(np.mean(ds < dr)), "quantiles": {"sister": np.quantile(ds, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
                                                                   "random": np.quantile(dr, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()}},
          open(f"{OUT}/reprog_sisters.json", "w"), indent=1)
print(f"sister pairs {len(pairs)}: median distance {np.median(ds):.2f} vs random same day {np.median(dr):.2f}; sister closer than its random partner {np.mean(ds < dr):.0%}")
print("wrote", OUT)
