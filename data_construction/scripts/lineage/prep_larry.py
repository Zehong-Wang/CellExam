"""LARRY in vitro (Weinreb et al., Science 2020; GEO GSE140802, GSM4185642) -> one h5ad.

  python -I scripts/lineage/prep_larry.py

Reads the six GSM4185642_stateFate_inVitro_* files from $VCB_DATA/downloads/larry_gse140802/ and
writes larry_invitro.h5ad next to them: X = the authors' normalised counts (CSR float32, as deposited; NOT raw counts),
obs = the authors' metadata (library, day, starting population, annotation, well, SPRING x / y) + clone id (the one
clone of the cell, -1 for none; cells with two clones are recorded), var = gene names.
"""
import gzip, os, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
try:
    import fast_matrix_market as fmm
except ImportError:                                                      # scipy >= 1.12 reads .mtx with the same code
    import scipy.io as fmm

D = os.environ["VCB_DATA"] + "/downloads/larry_gse140802"; P = f"{D}/GSM4185642_stateFate_inVitro_"
meta = pd.read_csv(P + "metadata.txt.gz", sep="\t")
genes = [l.strip() for l in gzip.open(P + "gene_names.txt.gz", "rt")]
X = fmm.mmread(P + "normed_counts.mtx.gz")
X = sp.csr_matrix(X, dtype=np.float32)
C = sp.csr_matrix(fmm.mmread(P + "clone_matrix.mtx.gz"))
print("X", X.shape, "nnz", X.nnz, "| meta", meta.shape, "| genes", len(genes), "| clones", C.shape, flush=True)
assert X.shape[0] == len(meta) == C.shape[0] and X.shape[1] == len(genes)
nclone = np.asarray((C > 0).sum(1)).ravel()
cid = np.full(len(meta), -1); one = nclone == 1
cid[one] = C[one].argmax(1).A.ravel() if hasattr(C[one].argmax(1), "A") else np.asarray(C[one].argmax(1)).ravel()
rs = np.asarray(X.sum(1)).ravel(); frac_int = float(np.mean(np.isclose(X.data[:5_000_000], np.round(X.data[:5_000_000]))))
print(f"row sums: min {rs.min():.2f} median {np.median(rs):.2f} max {rs.max():.2f}; share of integer-valued entries (first 5M) {frac_int:.3f}; "
      f"cells with 0 / 1 / 2+ clones: {(nclone == 0).sum()} / {(nclone == 1).sum()} / {(nclone >= 2).sum()}", flush=True)
obs = pd.DataFrame({"library": meta["Library"].to_numpy(), "barcode": meta["Cell barcode"].to_numpy(),
                    "day": meta["Time point"].to_numpy(float), "population": meta["Starting population"].to_numpy(),
                    "type": meta["Cell type annotation"].to_numpy(), "well": meta["Well"].to_numpy(int),
                    "x": meta["SPRING-x"].to_numpy(float), "y": meta["SPRING-y"].to_numpy(float),
                    "clone": cid, "n_clones": nclone}, index=[f"c{i}" for i in range(len(meta))])     # positional (no index alignment)
for c in ("library", "barcode", "population", "type"):
    obs[c] = pd.Categorical(np.asarray(obs[c], dtype=object))
a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(np.asarray(genes, dtype=object))))
a.var_names_make_unique()
a.write_h5ad(f"{D}/larry_invitro.h5ad", compression="gzip"); print("wrote", f"{D}/larry_invitro.h5ad")
