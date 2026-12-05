"""Read the cell table (obs) of a CELLxGENE h5ad over HTTP, without downloading the expression matrix.

  python -I cxg_read_obs.py <out_dir> <dataset_id> <h5ad_url>

Writes <out_dir>/<dataset_id>.obs.parquet (all categorical columns with <= 20,000 categories, plus a few numeric
QC columns), <dataset_id>.umap.parquet (if the file stores a UMAP; at most 60,000 random cells) and
<dataset_id>.meta.json (column list, sizes, timing). Only byte ranges of the file are fetched.
"""
import json, os, sys, time
import fsspec, h5py, numpy as np, pandas as pd

out, ds, url = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
t0 = time.time()
fs = fsspec.filesystem("https", client_kwargs={"headers": {"User-Agent": "research-client"}})
fo = fs.open(url, "rb", block_size=4 * 2**20, cache_type="readahead")
f = h5py.File(fo, "r")
obs = f["obs"]


def dec(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


n = None
cols, skipped, frame = [], [], {}
for k in obs.keys():
    v = obs[k]
    if isinstance(v, h5py.Group) and "codes" in v and "categories" in v:
        ncat = v["categories"].shape[0]
        cols.append((k, "categorical", int(ncat)))
        if ncat > 20000:
            skipped.append(k); continue
        codes = v["codes"][()]
        n = len(codes)
        cats = dec(v["categories"][()])
        # anndata may store duplicated category strings after decoding; make them unique
        cats = pd.Index(cats)
        if not cats.is_unique:
            cats = pd.Index([f"{c}__{i}" if d else c for i, (c, d) in enumerate(zip(cats, cats.duplicated()))])
        frame[k] = pd.Categorical.from_codes(codes, categories=cats)
    elif isinstance(v, h5py.Dataset):
        cols.append((k, str(v.dtype), None))
        if k in ("nCount_RNA", "nFeature_RNA", "n_genes", "total_counts", "n_counts", "nFeaturess_RNA", "n_genes_by_counts") and v.dtype.kind in "fiu":
            frame[k] = v[()]
df = pd.DataFrame(frame)
df.to_parquet(os.path.join(out, f"{ds}.obs.parquet"))

umap_key = None
if "obsm" in f:
    keys = list(f["obsm"].keys())
    cand = [k for k in keys if "umap" in k.lower()]
    if cand:
        umap_key = "X_umap" if "X_umap" in cand else cand[0]
        xy = f["obsm"][umap_key]
        if isinstance(xy, h5py.Dataset) and xy.shape[0] <= 5_000_000:
            xy = xy[()][:, :2]
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(len(xy), size=min(60000, len(xy)), replace=False))
            pd.DataFrame({"row": idx, "x": xy[idx, 0].astype("float32"), "y": xy[idx, 1].astype("float32")}).to_parquet(
                os.path.join(out, f"{ds}.umap.parquet"))
else:
    keys = []
n_vars = None
if "var" in f:
    vi = f["var"].attrs.get("_index", "_index")
    if vi in f["var"] and isinstance(f["var"][vi], h5py.Dataset):
        n_vars = int(f["var"][vi].shape[0])
meta = dict(dataset_id=ds, url=url, n_cells=n, n_vars=n_vars,
            columns=cols, skipped=skipped, obsm=keys, umap_key=umap_key, has_raw="raw" in f, seconds=round(time.time() - t0, 1))
json.dump(meta, open(os.path.join(out, f"{ds}.meta.json"), "w"), indent=1)
print(ds, n, "cells;", len(cols), "obs columns;", meta["seconds"], "s")
