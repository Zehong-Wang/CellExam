"""Backed h5ad reading and chunked pseudobulk.

X is never loaded whole. Blocks are read along the stored major axis (rows for
dense / CSR, columns for CSC), because slicing a backed CSC matrix by rows reads
the whole matrix. Normalisation is per cell: counts / library size * target_sum,
then log1p. A pseudobulk is the mean of the normalised cells (not log of the mean).
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def open_h5ad(path):
    """Open read-only in backed mode: obs / var in memory, X stays on disk."""
    return ad.read_h5ad(path, backed="r")


def _matrix(adata, layer):
    return adata.X if layer is None else adata.layers[layer]


def _blocks(X, chunk):
    """Yield (rows, cols, block) along the stored major axis; block is float CSR or ndarray."""
    n, m = X.shape
    by_col = getattr(X, "format", None) == "csc"
    for a in range(0, m if by_col else n, chunk):
        rows = slice(0, n) if by_col else slice(a, min(a + chunk, n))
        cols = slice(a, min(a + chunk, m)) if by_col else slice(0, m)
        b = X[rows, cols]
        b = sp.csr_matrix(b, dtype=np.float64) if sp.issparse(b) else np.asarray(b, dtype=np.float64)
        yield rows, cols, b


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def library_size(adata, layer=None, chunk=2048):
    """Total counts per cell (one pass over X)."""
    X = _matrix(adata, layer)
    lib = np.zeros(X.shape[0])
    for rows, _, b in _blocks(X, chunk):
        lib[rows] += np.asarray(b.sum(axis=1)).ravel()
    return lib


def looks_like_counts(adata, layer=None, chunk=2048):
    """True if the first block of X holds non-negative integers (i.e. raw counts)."""
    _, _, b = next(_blocks(_matrix(adata, layer), chunk))
    v = b.data if sp.issparse(b) else b
    return bool(np.all(v >= 0) and np.all(v == np.round(v)))


def _group_codes(labels):
    """Sorted group names (as str) and an int code per cell (-1 = missing label)."""
    s = pd.Series(labels).astype(object)
    ok = s.notna().to_numpy()
    names = s[ok].astype(str).to_numpy()
    groups = np.unique(names)
    codes = np.full(len(s), -1)
    codes[ok] = np.searchsorted(groups, names)
    return groups, codes


def _gene_index(adata, genes):
    if not adata.var_names.is_unique:
        raise ValueError("duplicate gene names: call adata.var_names_make_unique() first")
    if genes is None:
        return np.arange(adata.n_vars), list(adata.var_names)
    idx = adata.var_names.get_indexer(genes)
    if (idx < 0).any():
        raise KeyError(f"genes not in var_names: {[g for g, i in zip(genes, idx) if i < 0][:10]}")
    return idx, list(genes)


def _group_sums(adata, codes, n_groups, genes, target_sum, log1p, layer, chunk, lib):
    """Per-group sums of normalised values and of (value > 0), plus cells per group."""
    X = _matrix(adata, layer)
    n = X.shape[0]
    cols, names = _gene_index(adata, genes)
    scale = None
    if target_sum is not None:
        lib = library_size(adata, layer, chunk) if lib is None else np.asarray(lib, float)
        scale = np.divide(target_sum, lib, out=np.zeros(n), where=lib > 0)
    # groups x cells indicator; CSC so that slicing the cells of one row block is cheap. codes may be
    # 2-D (k x cells): a cell then belongs to up to k groups (e.g. one per split), all in one pass.
    C = np.atleast_2d(codes)
    r, c = np.nonzero(C >= 0)
    G = sp.csc_matrix((np.ones(len(c)), (C[r, c], c)), shape=(n_groups, n))
    total = np.zeros((n_groups, len(cols)))
    expressed = np.zeros_like(total)
    for rows, cs, b in _blocks(X, chunk):
        sel = (cols >= cs.start) & (cols < cs.stop)
        if not sel.any():
            continue
        b = b[:, cols[sel] - cs.start]
        if scale is not None:
            b = sp.diags(scale[rows]) @ b if sp.issparse(b) else b * scale[rows, None]
        if log1p:
            b = b.log1p() if sp.issparse(b) else np.log1p(b)
        Gr = G[:, rows]
        total[:, sel] += _dense(Gr @ b)
        expressed[:, sel] += _dense(Gr @ (b > 0).astype(np.float64))
    return total, expressed, np.asarray(G.sum(axis=1)).ravel().astype(int), names


def _tables(total, expressed, n, groups, names):
    n2 = n[:, None]
    mean = np.divide(total, n2, out=np.full_like(total, np.nan), where=n2 > 0)
    frac = np.divide(expressed, n2, out=np.full_like(total, np.nan), where=n2 > 0)
    idx = pd.Index(groups, name="group")
    return (pd.DataFrame(mean, index=idx, columns=names),
            pd.DataFrame(frac, index=idx, columns=names),
            pd.Series(n, index=idx, name="n_cells"))


def _labels(adata, groupby):
    return adata.obs[groupby] if isinstance(groupby, str) else groupby


def pseudobulk(adata, groupby, genes=None, target_sum=1e4, log1p=True, layer=None, chunk=2048, lib=None):
    """Mean normalised profile per group of obs[groupby] (a column name, or one label per cell);
    cells with a missing label are skipped.

    Returns (mean, frac, n_cells): groups x genes DataFrames of the mean value and of the
    fraction of cells with value > 0, and a Series of cell counts. target_sum=None skips
    library-size normalisation; pass `lib` (from library_size) to skip that pass.
    """
    groups, codes = _group_codes(_labels(adata, groupby))
    total, expressed, n, names = _group_sums(adata, codes, len(groups), genes, target_sum, log1p, layer, chunk, lib)
    return _tables(total, expressed, n, groups, names)


def split_half_pseudobulk(adata, groupby, seed=0, genes=None, target_sum=1e4, log1p=True, layer=None,
                          chunk=2048, lib=None):
    """Split each group's cells at random (fixed seed) into half A (floor(n/2) cells) and
    half B (the rest) and pseudobulk each half: a quick cell-level ceiling. For G3 truth
    (blocks, controls, >= 5 splits) use splits.half_splits + half_pseudobulk instead.

    Returns (half_a, half_b), each a (mean, frac, n_cells) tuple as in pseudobulk().
    """
    groups, codes = _group_codes(_labels(adata, groupby))
    ok = np.flatnonzero(codes >= 0)
    key = np.random.default_rng(seed).random(len(codes))
    order = ok[np.lexsort((key[ok], codes[ok]))]        # cells sorted by group, then random key
    c = codes[order]
    pos = np.arange(len(c)) - np.searchsorted(c, c)      # position of each cell within its group
    size = np.bincount(c, minlength=len(groups))
    codes2 = np.full(len(codes), -1)
    codes2[order] = 2 * c + (pos >= size[c] // 2)
    total, expressed, n, names = _group_sums(adata, codes2, 2 * len(groups), genes, target_sum, log1p,
                                             layer, chunk, lib)
    return (_tables(total[0::2], expressed[0::2], n[0::2], groups, names),
            _tables(total[1::2], expressed[1::2], n[1::2], groups, names))


def half_pseudobulk(adata, units, halves, keep=None, genes=None, target_sum=1e4, log1p=True, layer=None,
                    chunk=2048, lib=None):
    """Pseudobulk every unit in half A and in half B of a split (splits.half_split; cells with
    half -1 or keep=False are skipped). Returns (half_a, half_b) as split_half_pseudobulk; a unit
    absent from one side has n_cells 0 and NaN values there. With 2-D halves (splits x cells,
    from splits.half_splits) it returns one (half_a, half_b) per split, from a single pass over X.
    """
    groups, codes = _group_codes(units)
    H = np.atleast_2d(np.asarray(halves, dtype=int))
    ok = (codes >= 0) & (H >= 0) & (True if keep is None else np.asarray(keep, dtype=bool))
    G = 2 * len(groups)
    codes2 = np.where(ok, np.arange(len(H))[:, None] * G + 2 * codes + H, -1)
    total, expressed, n, names = _group_sums(adata, codes2, G * len(H), genes, target_sum, log1p, layer, chunk, lib)
    out = [tuple(_tables(total[o + h:o + G:2], expressed[o + h:o + G:2], n[o + h:o + G:2], groups, names)
                 for h in (0, 1)) for o in range(0, G * len(H), G)]
    return out[0] if np.ndim(halves) == 1 else out


def drop_small_groups(pb, min_cells):
    """Keep only groups with at least `min_cells` cells in a (mean, frac, n_cells) tuple."""
    mean, frac, n = pb
    keep = n.index[n >= min_cells]
    return mean.loc[keep], frac.loc[keep], n.loc[keep]


def cell_profiles(adata, rows, genes=None, target_sum=1e4, log1p=True, layer=None, chunk=2048, lib=None):
    """Normalised profiles of selected cells (integer row positions) as a cells x genes DataFrame.

    Reads X once in blocks (each cell is its own group), so fetch all needed cells in one call.
    """
    rows = np.asarray(rows, dtype=int)
    if len(np.unique(rows)) != len(rows):
        raise ValueError("rows must be unique")
    codes = np.full(adata.n_obs, -1)
    codes[rows] = np.arange(len(rows))
    total, _, _, names = _group_sums(adata, codes, len(rows), genes, target_sum, log1p, layer, chunk, lib)
    return pd.DataFrame(total, index=adata.obs_names[rows], columns=names)
