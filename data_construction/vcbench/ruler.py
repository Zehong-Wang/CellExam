"""Measure the ruler: rescaling, dynamic range fraction (DRF) and the ruler gate.

All functions work for higher- and lower-is-better metrics: direction comes from where
`ceiling` / `perfect` lie relative to `trivial`.
"""
import numpy as np

from .metrics import jackknife_se


def rescale(score, trivial, ceiling):
    """(score - trivial) / (ceiling - trivial): 0 = trivial baseline, 1 = ceiling; NaN if no range."""
    s, t, c = (np.asarray(v, dtype=float) for v in (score, trivial, ceiling))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(c != t, (s - t) / (c - t), np.nan)
    return float(out) if out.ndim == 0 else out


def drf(positive, negative, perfect=1.0):
    """DRF (Miller et al.) = (positive - negative) / (perfect - negative): the share of the metric's
    range that a positive control (split-half replicate, rendered as text) spans above the
    negative control (trivial answer)."""
    return float(rescale(positive, negative, perfect))


def gate(trivial, ceiling, se_gap, drf_value, k=5.0, drf_min=0.2):
    """Ruler gate: |ceiling - trivial| >= k * se_gap and DRF >= drf_min (DRF > 0 also fixes the
    direction). se_gap is the paired SE of ceiling - trivial. NaN inputs fail."""
    range_ok = bool(abs(ceiling - trivial) >= k * se_gap)
    drf_ok = bool(drf_value >= drf_min)
    return {"range_ok": range_ok, "drf_ok": drf_ok, "pass": range_ok and drf_ok}


def ruler_row(task, metric, chance, trivial, classical, ceiling, se_gap, perfect=1.0, classical_name="",
              se_trivial=np.nan, se_classical=np.nan, se_ceiling=np.nan, k=5.0, drf_min=0.2):
    """One ruler-report row (a dict). `classical` is the strongest non-LLM baseline; DRF uses
    the ceiling as positive and the trivial baseline as negative control."""
    d = drf(ceiling, trivial, perfect)
    g = gate(trivial, ceiling, se_gap, d, k, drf_min)
    return {"task": task, "metric": metric, "chance": chance, "trivial": trivial,
            "classical": classical, "classical_name": classical_name, "ceiling": ceiling, "perfect": perfect,
            "classical_rescaled": rescale(classical, trivial, ceiling), "drf": d,
            "se_trivial": se_trivial, "se_classical": se_classical, "se_ceiling": se_ceiling, "se_gap": se_gap,
            "gap_in_se": abs(ceiling - trivial) / se_gap if se_gap > 0 else np.nan,
            "gate_k": k, "gate_drf_min": drf_min, "range_ok": g["range_ok"], "drf_ok": g["drf_ok"],
            "gate_pass": g["pass"]}


def rescaled_jackknife(metric, units, truth, score, trivial, ceiling):
    """G12: raw metrics of three arms and the rescaled score, each with a jackknife SE over units;
    trivial and ceiling are recomputed inside every leave-one-unit-out replicate (the SE is that
    of the whole ratio). metric(truth, pred) -> float; truth / score / trivial / ceiling are
    per-item arrays sharing axis 0 with units (2-D units: see metrics.jackknife_se). All arms are
    scored on the same truth (half B, G3); the ceiling's prediction is e.g. the half-A estimate.
    Returns a dict: score, trivial, ceiling, gap (= ceiling - trivial), rescaled, se_* of each,
    n_units. Report the raw metrics next to the rescaled one, and gate on gap / se_gap."""
    def stat(y, s, t, c):
        ms, mt, mc = metric(y, s), metric(y, t), metric(y, c)
        return [ms, mt, mc, mc - mt, rescale(ms, mt, mc)]

    names = ("score", "trivial", "ceiling", "gap", "rescaled")
    full = stat(truth, score, trivial, ceiling)
    se = jackknife_se(stat, units, truth, score, trivial, ceiling)
    out = {k: float(v) for k, v in zip(names, full)}
    out.update({f"se_{k}": float(v) for k, v in zip(names, se)})
    out["n_units"] = int(len(np.unique(np.asarray(units))))
    return out
