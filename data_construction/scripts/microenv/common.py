"""Shared helpers for the microenvironment chapter (colon CosMx WTx, Heyn lab, Zenodo 15574384).

Section loading (QC-passing cells with a type), the contact graph (Delaunay triangulation of cell centres, edges
longer than CUT um removed), k-hop neighbour sets, and the text form of one cell (its most over-represented detected
genes compared with the whole section, with counts).
"""
import json, os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.spatial import Delaunay

COLON = os.environ["VCB_DATA"] + "/downloads/heyn2025_colon_wtx"
SECTIONS = ["110", "120", "210", "221", "222", "231", "232", "242"]
CUT = 30.0
NAMES = {k: v for k, v in json.load(open(os.path.join(os.path.dirname(__file__), "colon_type_names.json"))).items() if not k.startswith("_")}
DOMAIN = {"REF": "normal mucosa", "TVA": "adenoma", "CRC": "carcinoma"}
# task 3, patch setting: the authors' computed niches (obs `ctx`) -> patch roles; N3 / N6 / N8 merged (compositions correlate 0.75-0.93)
ROLE = {"N3": "R1", "N6": "R1", "N8": "R1", "N1": "R2", "N2": "R3", "N4": "R4", "N5": "R5", "N7": "R6", "N9": "R7", "N10": "R8"}
ROLE_NAME = {"R1": "epithelium-dominated area (densely packed epithelial cells)",
             "R2": "mucosa with epithelium and lamina propria (epithelial cells mixed with plasma cells, fibroblasts and T cells)",
             "R3": "plasma-cell-rich lamina propria",
             "R4": "dense fibrous stroma (myofibroblast-like fibroblasts with macrophages)",
             "R5": "stroma next to epithelium (fibroblasts, pericytes and macrophages beside epithelial cells)",
             "R6": "smooth muscle layer",
             "R7": "neutrophil-rich inflammatory area",
             "R8": "immune-cell aggregate (B cells, T cells and plasma cells with fibroblasts)"}


def last_json(reply, field):
    """The value of `field` in the LAST JSON object of a reply that has it (a model sometimes corrects itself and
    answers twice), or None."""
    dec, out, i = json.JSONDecoder(), None, 0
    text = reply or ""
    while (i := text.find("{", i)) >= 0:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1; continue
        if isinstance(obj, dict) and field in obj:
            out = obj[field]
        i = end
    return out


def load_section(sec):
    a = ad.read_h5ad(f"{COLON}/{sec}.h5ad")
    keep = (a.obs.fil.astype(str) == "True").to_numpy() & a.obs.lv2.notna().to_numpy()
    o = a.obs[keep]
    X = a.X[keep].tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X[keep])
    xy = o[["CenterX_global_mm", "CenterY_global_mm"]].to_numpy(float) * 1000.0
    dom = o.typ.astype(str).str.split("_").str[-1].str.replace(r"\d+$", "", regex=True).replace({"nan": None})
    meta = pd.DataFrame({"cell": o.index.astype(str), "type": o.lv2.astype(str).to_numpy(), "domain": dom.to_numpy(),
                         "fov": o.fov.astype(int).to_numpy(), "donor": o.did.astype(str).to_numpy(), "section": sec})
    return X.astype(np.float32), xy, meta, np.array(a.var_names)


def contact_graph(xy, cut=CUT):
    n = len(xy)
    tri = Delaunay(xy)
    e = np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1) <= cut]
    A = sp.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(np.float32).tocsr()


def hop_rings(A, i, kmax=3):
    """Cells at exactly 1, 2, ..., kmax contact steps from cell i (lists of indices, nearest rings first)."""
    seen, ring, rings = {i}, [i], []
    for _ in range(kmax):
        nxt = sorted(set(A[ring].indices) - seen)
        rings.append(nxt); seen |= set(nxt); ring = nxt
    return rings


def section_fraction(X):
    tot = np.asarray(X.sum(0)).ravel()
    return tot / tot.sum()


def cell_genes(X, i, genes, frac, n=20):
    """The cell's n most over-represented detected genes: genes counted at least twice first, ranked by observed /
    expected (expected = library size x the gene's share of the section); then single-count genes, same ranking."""
    row = X[i]; idx, cnt = row.indices, row.data
    lib = cnt.sum()
    enr = cnt / (lib * frac[idx] + 1e-12)
    order = np.lexsort((-enr, (cnt < 2).astype(int)))[:n]
    return [(genes[idx[j]], int(cnt[j])) for j in order], int(lib)


def fmt_cell(gl, lib):
    return f"{lib} RNA molecules; " + ", ".join(f"{g} {c}" for g, c in gl)
