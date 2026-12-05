"""Held-out halves (G3), cell-count balancing, null pseudo-perturbations (G14) and the
pre-registration manifest of filters (G9).

G3: every arm (trivial, classical, ceiling, model) is scored on the same half B; half A only
feeds what the model is shown (singles, controls, references). Controls are a unit like any
other, so they are split too. A split gives each cell 0 (half A), 1 (half B) or -1 (left
out). Cells of one block (gem group, channel, well, embryo, clone, mouse) stay together.
"""
import datetime
import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import CODE_DIR
from .controls import stable_seed
from .items import data_path, sha256_file

MIN_SPLITS = 5    # G3: average over at least 5 random splits
# G9: data a filter may use; never half-B / test expression values or labels.
#   train / dev / halfA: data of those units / that half only;
#   counts: count-only design rules (cells, nuclei, embryos per unit, in any half, e.g. '>= 30 nuclei per
#       dose in replicate 2'); no expression value and no label;
#   metadata: metadata-only filters and draws (guide QC flags, gene lists and annotation, a random
#       dev / test draw over unit ids); no expression data at all.
FILTER_DATA = ("train", "dev", "halfA", "counts", "metadata")


def _codes(labels):
    """Integer code per cell, -1 for a missing label (None / NaN)."""
    return pd.factorize(np.asarray(labels, dtype=object))[0]


def half_split(units, blocks=None, seed=0, strata=None, shared=False):
    """One G3 split: 0 = half A, 1 = half B, -1 = left out, per cell.

    units: per-cell unit label (perturbation, compound x dose, clone, ...), including the
        control label, so controls are split as well.
    blocks: per-cell group whose cells stay together (gem group, channel, well, embryo, clone);
        None = every cell is its own block.
    strata: per-cell label to balance over (e.g. gem group when blocks=None): blocks are dealt
        within each (unit, stratum), so both halves get the same mix. Constant within a block.
    shared: one assignment of blocks for all units, for blocks crossed with units (gem groups,
        channels): the two halves then share no batch, controls included.
    Blocks are dealt in random order, each to the half with fewer cells so far in its (unit,
    stratum), then in its unit (everything if shared), then at random; with blocks=None both
    are balanced to +-1 cell. Units that end up on one side only (e.g. a single block) get -1.
    """
    u = _codes(units)
    n = len(u)
    b = np.arange(n) if blocks is None else _codes(blocks)
    s = np.zeros(n, dtype=int) if strata is None else _codes(strata)
    ok = (u >= 0) & (b >= 0) & (s >= 0)
    g = np.zeros(n, dtype=np.int64) if shared else u.astype(np.int64)
    key = g * (b.max() + 1) + b                         # one id per (dealing group, block)
    _, first, inv = np.unique(key[ok], return_index=True, return_inverse=True)
    g_blk, s_blk = g[ok][first], s[ok][first]
    if np.any(s[ok] != s_blk[inv]):
        raise ValueError("strata must be constant within a block")
    size = np.bincount(inv).tolist()
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(first)), s_blk, g_blk))
    ties = rng.random(len(first)) < 0.5
    by_stratum, by_group, side = {}, {}, np.empty(len(first), dtype=np.int8)
    for i, gi, si in zip(order.tolist(), g_blk[order].tolist(), s_blk[order].tolist()):
        t, T = by_stratum.setdefault((gi, si), [0, 0]), by_group.setdefault(gi, [0, 0])
        h = int(t[1] < t[0]) if t[0] != t[1] else int(T[1] < T[0]) if T[0] != T[1] else int(ties[i])
        side[i] = h
        t[h] += size[i]
        T[h] += size[i]
    half = np.full(n, -1, dtype=np.int8)
    half[ok] = side[inv]
    one_sided = [np.bincount(u[half == h], minlength=u.max() + 1) == 0 for h in (0, 1)]
    half[ok & (one_sided[0] | one_sided[1])[np.maximum(u, 0)]] = -1
    return half


def half_splits(units, blocks=None, n_splits=MIN_SPLITS, seed=0, strata=None, shared=False):
    """n_splits >= 5 half_split()s with seeds stable_seed(seed, j), j = 0, 1, ...; array (n_splits, n_cells).

    shared=True deals one partition of the blocks, and with few blocks (8 gem groups) a seed often
    repeats an earlier partition or its mirror (halves swapped), which would count one split twice.
    Such draws are skipped, so the splits are distinct partitions; while no repeat occurs, split k
    uses seed j = k as before. Raises if fewer than n_splits distinct partitions turn up in
    20 * n_splits + 100 draws (too few blocks for G3).
    """
    if n_splits < MIN_SPLITS:
        raise ValueError(f"G3 needs at least {MIN_SPLITS} splits")
    if not shared:
        return np.stack([half_split(units, blocks, stable_seed(seed, k), strata) for k in range(n_splits)])
    out = []
    for j in range(20 * n_splits + 100):
        h = half_split(units, blocks, stable_seed(seed, j), strata, shared=True)
        mirror = np.where(h >= 0, 1 - h, h)
        if not any(np.array_equal(h, p) or np.array_equal(mirror, p) for p in out):
            out.append(h)
            if len(out) == n_splits:
                return np.stack(out)
    raise ValueError(f"only {len(out)} distinct partitions of the blocks; G3 needs {n_splits}")


def balance_cells(units, halves, seed, n=None):
    """Keep the same number of cells on every side of each unit, chosen at random (G2 / G3:
    ceilings and arms compared at equal cell counts): min over sides, or exactly n per side
    (units with fewer are dropped). `halves` is any side label >= 0 (0/1 halves, or screen ids
    for a cross-screen ceiling); -1 = left out. Returns a boolean mask over cells."""
    u, h = _codes(units), np.asarray(halves, dtype=int)
    ok = (u >= 0) & (h >= 0)
    n_sides = h.max() + 1
    counts = np.zeros((u.max() + 1, n_sides), dtype=int)
    np.add.at(counts, (u[ok], h[ok]), 1)
    k = counts.min(axis=1)
    if n is not None:
        k = np.where(k >= n, n, 0)
    idx = np.flatnonzero(ok)
    grp = u[idx] * n_sides + h[idx]
    idx = idx[np.lexsort((np.random.default_rng(seed).random(len(idx)), grp))]
    grp = u[idx] * n_sides + h[idx]
    rank = np.arange(len(idx)) - np.searchsorted(grp, grp)   # position within (unit, side)
    keep = np.zeros(len(u), dtype=bool)
    keep[idx[rank < k[u[idx]]]] = True
    return keep


def null_units(units, halves, control, n_null, size, seed, blocks=None, prefix="null"):
    """G14 pseudo-perturbations ('nothing happened' items) made of control cells.

    In each half, n_null disjoint sets of `size` control cells (or `size` whole blocks, e.g.
    control embryos, if `blocks` is given) are drawn at random and relabelled prefix000,
    prefix001, ...: the same name in both halves but different cells, like a real unit. The
    other controls stay the reference, which must keep at least half of them. Returns the new
    per-cell labels. Truth for these units is 'no effect'; hash their ids (items.hash_id) and
    put the prefix and the control label among the forbidden prompt strings.
    """
    lab = np.asarray(units, dtype=object).copy()
    h = np.asarray(halves)
    blk = np.arange(len(lab)) if blocks is None else _codes(blocks)
    rng = np.random.default_rng(seed)
    for side in (0, 1):
        pool = np.unique(blk[(lab == control) & (h == side)])
        if n_null * size > len(pool) // 2:
            raise ValueError(f"half {side}: {len(pool)} control blocks, too few for {n_null} x {size}")
        pick = rng.choice(pool, n_null * size, replace=False).reshape(n_null, size)
        for k, chosen in enumerate(pick):
            lab[np.isin(blk, chosen) & (lab == control) & (h == side)] = f"{prefix}{k:03d}"
    return lab


# ---- G9: pre-registration manifest -------------------------------------------------------

def prereg_path():
    return data_path("prereg", "manifest.json")


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def init_prereg(path=None):
    """Create the manifest skeleton if it does not exist yet; returns its path."""
    path = path or prereg_path()
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        spec = os.path.join(CODE_DIR, "design", "task_spec_v1.md")
        _write(path, {
            "about": ("Pre-registration manifest (task_spec_v1 G9). Every unit / item filter is recorded "
                      "with the data it used (train, dev, halfA, counts-only or metadata-only; never the "
                      "expression values or labels of the scored half B or test) "
                      "and the sha256 of the selected id list."),
            "created": datetime.date.today().isoformat(),
            "spec": "design/task_spec_v1.md",
            "spec_sha256": sha256_file(spec) if os.path.exists(spec) else None,
            "id_hash": "sha256 of the sorted unique raw ids (before items.hash_id), one per line",
            "filters": []})
    return path


def ids_sha256(ids):
    """sha256 of the sorted, de-duplicated ids (as str), one per line."""
    return hashlib.sha256("\n".join(sorted({str(i) for i in ids})).encode()).hexdigest()


def record_filter(task, name, description, ids, data_used, params=None, replace=False, path=None):
    """G9: register one filter in the manifest (created if missing) and return its entry.

    data_used: one of FILTER_DATA ('train', 'dev', 'halfA', 'counts', 'metadata') or a list of them;
    anything else raises (a filter must not see the data it will be scored on; see FILTER_DATA for
    what 'counts' and 'metadata' allow). Recording the same (task, name) again with the same
    ids is a no-op; with other ids it raises unless replace=True, which keeps the old entry
    marked as superseded.
    """
    used = [data_used] if isinstance(data_used, str) else list(data_used)
    if not used or any(d not in FILTER_DATA for d in used):
        raise ValueError(f"G9: a filter may only use {FILTER_DATA}, got {used}")
    path = init_prereg(path)
    with open(path, encoding="utf-8") as f:
        man = json.load(f)
    entry = {"task": task, "name": name, "description": description, "data_used": used,
             "params": params or {}, "n_ids": len({str(i) for i in ids}), "sha256": ids_sha256(ids),
             "recorded": datetime.datetime.now().isoformat(timespec="seconds")}
    live = [e for e in man["filters"] if e["task"] == task and e["name"] == name and "superseded" not in e]
    if live:
        if live[0]["sha256"] == entry["sha256"] and live[0]["data_used"] == used:
            return live[0]
        if not replace:
            raise ValueError(f"filter {task}/{name} is already registered with other ids; pass replace=True")
        live[0]["superseded"] = entry["recorded"]
    man["filters"].append(entry)
    _write(path, man)
    return entry
