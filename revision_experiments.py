"""Reproducible experiments for the GGG-MADM manuscript.

Outputs
-------
results/example_nominal.csv
results/example_sensitivity.csv
results/example_structural_weights.csv
results/example_propagation_depth.csv
results/example_perturbation.csv
results/controlled_interaction_replications.csv
results/controlled_interaction_summary.csv
results/controlled_interaction_contrasts.csv
results/controlled_interaction_design.csv
results/realdata_benchmarks.csv
results/realdata_topologies.csv
results/realdata_rank_reversal.csv
results/runtime_scaling.csv

The public-data experiment uses UCI Wine Quality (red wine, 1,599 rows).
The sensory quality label is used only for external validation. Feature
directions and attribute weights are estimated on a fixed 70% calibration
split and evaluated on the held-out 30% split.
"""

from __future__ import annotations

import csv
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "wine_quality" / "winequality-red.csv"
RESULTS = ROOT / "results"
SEED = 2026


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average ranks, 1-based, with deterministic handling of ties."""
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(x @ x) * float(y @ y))
    return 0.0 if den == 0 else float((x @ y) / den)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata_average(x), rankdata_average(y))


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-b; O(n^2) is adequate for the 480-row holdout set."""
    x = np.asarray(x)
    y = np.asarray(y)
    concordant = discordant = tie_x = tie_y = 0
    n = len(x)
    for i in range(n - 1):
        dx = np.sign(x[i] - x[i + 1 :])
        dy = np.sign(y[i] - y[i + 1 :])
        prod = dx * dy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
        tie_x += int(np.sum((dx == 0) & (dy != 0)))
        tie_y += int(np.sum((dy == 0) & (dx != 0)))
    den = math.sqrt(
        (concordant + discordant + tie_x)
        * (concordant + discordant + tie_y)
    )
    return 0.0 if den == 0 else (concordant - discordant) / den


def ndcg_at_fraction(scores: np.ndarray, relevance: np.ndarray, fraction=0.10) -> float:
    n = len(scores)
    k = max(1, int(math.ceil(n * fraction)))
    rel = np.asarray(relevance, dtype=float)
    rel = rel - rel.min()
    predicted = rel[np.argsort(-scores, kind="mergesort")[:k]]
    ideal = np.sort(rel)[::-1][:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum((2.0**predicted - 1.0) * discounts))
    idcg = float(np.sum((2.0**ideal - 1.0) * discounts))
    return 0.0 if idcg == 0 else dcg / idcg


def possibility(x: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    """Monotone priority-support map for benefit-oriented normalized inputs."""
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0) ** exponent


def aggregate_support(midpoints: np.ndarray, weights: np.ndarray, exponent=1.0) -> np.ndarray:
    """IGWA support coordinate; component axis is the last axis."""
    midpoints = np.asarray(midpoints, dtype=float)
    weights = np.asarray(weights, dtype=float)
    positive = weights > 0
    if not np.any(positive):
        raise ValueError("At least one structural weight must be positive")
    w = weights[positive] / weights[positive].sum()
    p = possibility(midpoints[..., positive], exponent)
    # Zero-weight components are removed, so 0^0 never occurs.
    return 1.0 - np.prod(np.power(1.0 - p, w), axis=-1)


def span_greyness(intervals: np.ndarray) -> np.ndarray:
    intervals = np.asarray(intervals, dtype=float)
    return intervals[..., :, 1].max(axis=-1) - intervals[..., :, 0].min(axis=-1)


def union_gap_ratio(intervals: np.ndarray) -> np.ndarray:
    """Diagnostic gap ratio; not used as the main greyness coordinate."""
    intervals = np.asarray(intervals, dtype=float)
    span = span_greyness(intervals)
    occupied = np.sum(intervals[..., :, 1] - intervals[..., :, 0], axis=-1)
    return np.divide(span - occupied, span, out=np.zeros_like(span), where=span > 0)


def whiten(intervals: np.ndarray, weights: np.ndarray, theta: float) -> np.ndarray:
    intervals = np.asarray(intervals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    positive = weights > 0
    w = weights[positive] / weights[positive].sum()
    points = (1.0 - theta) * intervals[..., positive, 0] + theta * intervals[..., positive, 1]
    return np.sum(points * w, axis=-1)


def confidence_preserving_matrix(
    edge_intervals: np.ndarray,
    edge_mask: np.ndarray,
    component_weights: np.ndarray,
    theta: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return M, conditional Phi, whitened C, and greyness delta.

    Off-diagonal mass is S_pq / sum(C_pr); discounted mass is assigned to the
    diagonal. If the undiscounted denominator is zero, the row falls back to
    the identity. Thus uniform edge greyness still changes total propagation.
    """
    m = edge_intervals.shape[0]
    c = whiten(edge_intervals, component_weights, theta) * edge_mask
    delta = span_greyness(edge_intervals) * edge_mask
    np.fill_diagonal(c, 0.0)
    np.fill_diagonal(delta, 0.0)
    s = (1.0 - lam * delta) * c
    np.fill_diagonal(s, 0.0)
    M = np.zeros((m, m), dtype=float)
    phi = np.zeros((m, m), dtype=float)
    for p in range(m):
        base = float(c[p].sum())
        adjusted = float(s[p].sum())
        if base <= 0:
            M[p, p] = 1.0
            continue
        M[p] = s[p] / base
        M[p, p] = 1.0 - adjusted / base
        if adjusted > 0:
            phi[p] = s[p] / adjusted
            phi[p, p] = 0.0
    if not np.allclose(M.sum(axis=1), 1.0, atol=1e-12):
        raise AssertionError("M must be row stochastic")
    return M, phi, c, delta


def propagate(z: np.ndarray, M: np.ndarray, eta: float, steps: int = 1) -> np.ndarray:
    T = eta * np.eye(M.shape[0]) + (1.0 - eta) * M
    return np.asarray(z, dtype=float) @ np.linalg.matrix_power(T.T, steps)


def restart_stationary(z: np.ndarray, M: np.ndarray, eta: float) -> np.ndarray:
    a = np.eye(M.shape[0]) - (1.0 - eta) * M.T
    return eta * np.asarray(z, dtype=float) @ np.linalg.inv(a)


def topsis(
    P: np.ndarray,
    g: np.ndarray,
    attribute_weights: np.ndarray,
    include_greyness: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=float)
    g = np.asarray(g, dtype=float)
    w = np.asarray(attribute_weights, dtype=float)
    w = w / w.sum()
    p_plus, p_minus = P.max(axis=0), P.min(axis=0)
    if include_greyness:
        g_plus, g_minus = g.min(axis=0), g.max(axis=0)
        d_plus = np.sqrt(0.5 * np.sum(w * ((P - p_plus) ** 2 + (g - g_plus) ** 2), axis=1))
        d_minus = np.sqrt(0.5 * np.sum(w * ((P - p_minus) ** 2 + (g - g_minus) ** 2), axis=1))
    else:
        d_plus = np.sqrt(np.sum(w * (P - p_plus) ** 2, axis=1))
        d_minus = np.sqrt(np.sum(w * (P - p_minus) ** 2, axis=1))
    den = d_plus + d_minus
    cc = np.divide(d_minus, den, out=np.full_like(den, 0.5), where=den > 0)
    return d_plus, d_minus, cc


# ---------------------------------------------------------------------------
# Four-alternative worked example


EXAMPLE_INTERVALS = np.array(
    [
        [
            [[0.55, 0.60], [0.75, 0.80]],
            [[0.50, 0.55], [0.65, 0.70]],
            [[0.20, 0.25], [0.40, 0.45]],
            [[0.30, 0.35], [0.50, 0.55]],
        ],
        [
            [[0.35, 0.40], [0.55, 0.60]],
            [[0.70, 0.75], [0.80, 0.85]],
            [[0.10, 0.15], [0.25, 0.30]],
            [[0.40, 0.45], [0.65, 0.70]],
        ],
        [
            [[0.20, 0.25], [0.40, 0.45]],
            [[0.30, 0.35], [0.50, 0.55]],
            [[0.60, 0.65], [0.75, 0.80]],
            [[0.50, 0.55], [0.70, 0.75]],
        ],
        [
            [[0.65, 0.70], [0.85, 0.90]],
            [[0.45, 0.50], [0.60, 0.65]],
            [[0.35, 0.40], [0.55, 0.60]],
            [[0.25, 0.30], [0.40, 0.45]],
        ],
    ],
    dtype=float,
)


def example_edges() -> tuple[np.ndarray, np.ndarray]:
    m = 4
    e = np.zeros((m, m, 2, 2), dtype=float)
    mask = np.zeros((m, m), dtype=float)
    values = {
        (0, 1): [[0.40, 0.45], [0.60, 0.65]],
        (0, 2): [[0.35, 0.40], [0.55, 0.60]],
        (0, 3): [[0.20, 0.25], [0.40, 0.45]],
        (1, 2): [[0.30, 0.35], [0.50, 0.55]],
        (1, 3): [[0.25, 0.30], [0.45, 0.50]],
        (2, 3): [[0.40, 0.45], [0.65, 0.70]],
    }
    for (i, j), v in values.items():
        e[i, j] = e[j, i] = np.asarray(v)
        mask[i, j] = mask[j, i] = 1.0
    return e, mask


def run_example(
    omega_first=0.5,
    exponent=1.0,
    theta=0.5,
    eta=0.6,
    lam=0.5,
    attribute_weights=np.array([0.30, 0.25, 0.25, 0.20]),
    intervals=EXAMPLE_INTERVALS,
    edge_intervals=None,
) -> dict:
    cw = np.array([omega_first, 1.0 - omega_first])
    mid = intervals.mean(axis=-1)
    P = aggregate_support(mid, cw, exponent)
    g = span_greyness(intervals)
    default_edges, mask = example_edges()
    edges = default_edges if edge_intervals is None else edge_intervals
    M, phi, c, delta = confidence_preserving_matrix(edges, mask, cw, theta, lam)
    Pp = propagate(P, M, eta)
    gp = propagate(g, M, eta)
    dp, dm, cc = topsis(Pp, gp, attribute_weights)
    return {
        "P": P,
        "g": g,
        "M": M,
        "phi": phi,
        "C": c,
        "delta": delta,
        "Pp": Pp,
        "gp": gp,
        "dplus": dp,
        "dminus": dm,
        "cc": cc,
    }


def example_experiments() -> None:
    names = ["X1", "X2", "X3", "X4"]
    nominal = run_example()
    rows = []
    base = run_example(eta=1.0)
    for i, name in enumerate(names):
        rows.append(
            {
                "alternative": name,
                "d_plus": f"{nominal['dplus'][i]:.6f}",
                "d_minus": f"{nominal['dminus'][i]:.6f}",
                "cc": f"{nominal['cc'][i]:.6f}",
                "baseline_cc_eta1": f"{base['cc'][i]:.6f}",
            }
        )
    write_csv(RESULTS / "example_nominal.csv", rows)

    matrix_rows = []
    for matrix_name in ["P", "g", "Pp", "gp", "M"]:
        matrix = nominal[matrix_name]
        for i in range(matrix.shape[0]):
            matrix_rows.append(
                {
                    "matrix": matrix_name,
                    "row": i + 1,
                    **{f"c{j+1}": f"{matrix[i, j]:.6f}" for j in range(matrix.shape[1])},
                }
            )
    write_csv(RESULTS / "example_nominal_matrices.csv", matrix_rows)

    # Audit the originally submitted Table 9 under its original trapezoidal
    # map and row-normalized influence formula. This reproduces the reviewer's
    # X1 value (about 0.871) and documents why 0.927 was incorrect.
    def old_trapezoid(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        out = np.where((x >= 0) & (x < 0.45), x / 0.45, out)
        out = np.where((x >= 0.45) & (x <= 0.55), 1.0, out)
        out = np.where((x > 0.55) & (x <= 1), (1.0 - x) / 0.45, out)
        return out

    cw_audit = np.array([0.3, 0.7])
    p_audit = 1.0 - np.prod(
        np.power(1.0 - old_trapezoid(EXAMPLE_INTERVALS.mean(axis=-1)), cw_audit),
        axis=-1,
    )
    g_audit = span_greyness(EXAMPLE_INTERVALS)
    e_audit, mask_audit = example_edges()
    c_audit = whiten(e_audit, cw_audit, 0.5) * mask_audit
    d_audit = span_greyness(e_audit) * mask_audit
    s_audit = (1.0 - 0.5 * d_audit) * c_audit
    np.fill_diagonal(s_audit, 0.0)
    phi_audit = np.divide(
        s_audit,
        s_audit.sum(axis=1, keepdims=True),
        out=np.zeros_like(s_audit),
        where=s_audit.sum(axis=1, keepdims=True) > 0,
    )
    p_audit = 0.6 * p_audit + 0.4 * p_audit @ phi_audit.T
    g_audit = 0.6 * g_audit + 0.4 * g_audit @ phi_audit.T
    _, _, cc_audit = topsis(p_audit, g_audit, np.array([0.30, 0.25, 0.25, 0.20]))
    write_csv(
        RESULTS / "legacy_table9_audit.csv",
        [
            {
                "setting": "original formula with component weights (0.3,0.7)",
                **{names[i]: f"{cc_audit[i]:.6f}" for i in range(4)},
            }
        ],
    )

    grid_rows = []
    all_cc = []
    all_phi = []
    all_M = []
    for theta in np.linspace(0, 1, 5):
        for eta in [0.30, 0.45, 0.60, 0.75, 0.90]:
            for lam in np.linspace(0, 1, 5):
                r = run_example(theta=float(theta), eta=eta, lam=float(lam))
                all_cc.append(r["cc"])
                all_phi.append(r["phi"])
                all_M.append(r["M"])
                order = ">".join(names[i] for i in np.argsort(-r["cc"]))
                grid_rows.append(
                    {
                        "theta": f"{theta:.2f}",
                        "eta": f"{eta:.2f}",
                        "lambda": f"{lam:.2f}",
                        "X1": f"{r['cc'][0]:.6f}",
                        "X2": f"{r['cc'][1]:.6f}",
                        "X3": f"{r['cc'][2]:.6f}",
                        "X4": f"{r['cc'][3]:.6f}",
                        "order": order,
                    }
                )
    write_csv(RESULTS / "example_grid_all_125.csv", grid_rows)
    all_cc = np.asarray(all_cc)
    summary = []
    for i, name in enumerate(names):
        summary.append(
            {
                "alternative": name,
                "min_cc": f"{all_cc[:, i].min():.6f}",
                "max_cc": f"{all_cc[:, i].max():.6f}",
                "rank_min": int(np.min([np.where(np.argsort(-x) == i)[0][0] + 1 for x in all_cc])),
                "rank_max": int(np.max([np.where(np.argsort(-x) == i)[0][0] + 1 for x in all_cc])),
            }
        )
    write_csv(RESULTS / "example_sensitivity.csv", summary)
    phi_range = np.max(np.asarray(all_phi), axis=0) - np.min(np.asarray(all_phi), axis=0)
    M_range = np.max(np.asarray(all_M), axis=0) - np.min(np.asarray(all_M), axis=0)
    write_csv(
        RESULTS / "example_matrix_variation.csv",
        [
            {
                "matrix": "conditional_Phi",
                "max_entry_range": f"{phi_range.max():.6f}",
            },
            {"matrix": "confidence_preserving_M", "max_entry_range": f"{M_range.max():.6f}"},
        ],
    )

    weight_rows = []
    for omega in [0.3, 0.5, 0.7]:
        r = run_example(omega_first=omega)
        weight_rows.append(
            {
                "weights": f"({omega:.1f},{1-omega:.1f})",
                **{names[i]: f"{r['cc'][i]:.6f}" for i in range(4)},
                "order": ">".join(names[i] for i in np.argsort(-r["cc"])),
            }
        )
    write_csv(RESULTS / "example_structural_weights.csv", weight_rows)

    attribute_rows = []
    profiles = {
        "nominal": np.array([0.30, 0.25, 0.25, 0.20]),
        "equal": np.array([0.25, 0.25, 0.25, 0.25]),
        "a1_heavy": np.array([0.40, 0.25, 0.20, 0.15]),
        "a4_heavy": np.array([0.15, 0.20, 0.25, 0.40]),
    }
    for label, profile in profiles.items():
        r = run_example(attribute_weights=profile)
        attribute_rows.append(
            {
                "profile": label,
                "weights": "(" + ",".join(f"{v:.2f}" for v in profile) + ")",
                **{names[i]: f"{r['cc'][i]:.6f}" for i in range(4)},
                "order": ">".join(names[i] for i in np.argsort(-r["cc"])),
            }
        )
    write_csv(RESULTS / "example_attribute_weights.csv", attribute_rows)

    transform_rows = []
    for exponent in [0.75, 1.0, 1.25]:
        r = run_example(exponent=exponent)
        transform_rows.append(
            {
                "exponent": f"{exponent:.2f}",
                **{names[i]: f"{r['cc'][i]:.6f}" for i in range(4)},
                "order": ">".join(names[i] for i in np.argsort(-r["cc"])),
            }
        )
    write_csv(RESULTS / "example_monotone_transforms.csv", transform_rows)

    depth_rows = []
    r = run_example()
    for label, Pp, gp in [
        ("one_step", propagate(r["P"], r["M"], 0.6, 1), propagate(r["g"], r["M"], 0.6, 1)),
        ("two_step", propagate(r["P"], r["M"], 0.6, 2), propagate(r["g"], r["M"], 0.6, 2)),
        ("five_step", propagate(r["P"], r["M"], 0.6, 5), propagate(r["g"], r["M"], 0.6, 5)),
        ("twenty_step", propagate(r["P"], r["M"], 0.6, 20), propagate(r["g"], r["M"], 0.6, 20)),
        ("restart_fixed_point", restart_stationary(r["P"], r["M"], 0.6), restart_stationary(r["g"], r["M"], 0.6)),
    ]:
        _, _, cc = topsis(Pp, gp, np.array([0.30, 0.25, 0.25, 0.20]))
        dispersion = float(np.mean(np.ptp(Pp, axis=1)))
        depth_rows.append(
            {
                "propagation": label,
                **{names[i]: f"{cc[i]:.6f}" for i in range(4)},
                "mean_within_row_support_range": f"{dispersion:.6f}",
                "order": ">".join(names[i] for i in np.argsort(-cc)),
            }
        )
    write_csv(RESULTS / "example_propagation_depth.csv", depth_rows)

    rng = np.random.default_rng(SEED)
    perturb_rows = []
    for eps in [0.005, 0.010, 0.020]:
        n_draws = 1000
        nominal_order = tuple(np.argsort(-nominal["cc"]))
        stable = 0
        min_gap = 1.0
        for _ in range(n_draws):
            noise = rng.uniform(-eps, eps, size=EXAMPLE_INTERVALS.shape)
            pert = np.clip(EXAMPLE_INTERVALS + noise, 0.0, 1.0)
            pert.sort(axis=-1)
            # Preserve component order if random endpoint movements overlap.
            pert[..., 1, 0] = np.maximum(pert[..., 1, 0], pert[..., 0, 1])
            pert[..., 1, 1] = np.maximum(pert[..., 1, 1], pert[..., 1, 0])
            base_edges, _ = example_edges()
            edge_noise = rng.uniform(-eps, eps, size=base_edges.shape)
            pert_edges = np.clip(base_edges + edge_noise, 0.0, 1.0)
            pert_edges.sort(axis=-1)
            pert_edges[..., 1, 0] = np.maximum(
                pert_edges[..., 1, 0], pert_edges[..., 0, 1]
            )
            pert_edges[..., 1, 1] = np.maximum(
                pert_edges[..., 1, 1], pert_edges[..., 1, 0]
            )
            # Restore symmetry after independent array perturbations.
            upper = np.triu(np.ones((4, 4), dtype=bool), 1)
            for i, j in zip(*np.where(upper)):
                pert_edges[j, i] = pert_edges[i, j]
            rr = run_example(intervals=pert, edge_intervals=pert_edges)
            order = tuple(np.argsort(-rr["cc"]))
            stable += order == nominal_order
            ordered = rr["cc"][list(order)]
            min_gap = min(min_gap, float(np.min(ordered[:-1] - ordered[1:])))
        perturb_rows.append(
            {
                "endpoint_perturbation": f"±{eps:.3f}",
                "draws": n_draws,
                "unchanged_full_order": stable,
                "unchanged_rate": f"{stable/n_draws:.4f}",
                "minimum_adjacent_gap": f"{min_gap:.6f}",
            }
        )
    write_csv(RESULTS / "example_perturbation.csv", perturb_rows)


# ---------------------------------------------------------------------------
# Controlled interaction-and-uncertainty benchmark


def controlled_edges(m: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a fixed sparse graph, its central strengths, and two-interval GGNs."""
    mask = np.zeros((m, m), dtype=float)
    strength = np.zeros((m, m), dtype=float)
    for i in range(m):
        j = (i + 1) % m
        mask[i, j] = mask[j, i] = 1.0
        strength[i, j] = strength[j, i] = 0.55 + 0.05 * (i % 4)
    for i, j, value in [(0, 4, 0.85), (1, 5, 0.75), (2, 6, 0.80), (3, 7, 0.70)]:
        mask[i, j] = mask[j, i] = 1.0
        strength[i, j] = strength[j, i] = value

    intervals = np.zeros((m, m, 2, 2), dtype=float)
    intervals[..., 0, 0] = np.clip(strength - 0.08, 0.0, 1.0)
    intervals[..., 0, 1] = np.clip(strength - 0.04, 0.0, 1.0)
    intervals[..., 1, 0] = np.clip(strength + 0.04, 0.0, 1.0)
    intervals[..., 1, 1] = np.clip(strength + 0.08, 0.0, 1.0)
    return mask, strength, intervals


def controlled_interaction_run(seed: int, n: int = 600, m: int = 8) -> dict[str, dict[str, float]]:
    """Evaluate mechanism recovery when interactions and uncertainty both affect utility."""
    rng = np.random.default_rng(seed)
    latent = 0.15 + 0.70 * rng.beta(2.0, 2.0, size=(n, m))
    half_span = rng.uniform(0.02, 0.10, size=(n, m))
    vertex_intervals = np.empty((n, m, 2, 2), dtype=float)
    vertex_intervals[..., 0, 0] = latent - half_span
    vertex_intervals[..., 0, 1] = latent - 0.30 * half_span
    vertex_intervals[..., 1, 0] = latent + 0.30 * half_span
    vertex_intervals[..., 1, 1] = latent + half_span

    component_weights = np.array([0.5, 0.5])
    P = aggregate_support(vertex_intervals.mean(axis=-1), component_weights)
    g = span_greyness(vertex_intervals)
    mask, strength, edge_intervals = controlled_edges(m)
    theta = lam = 0.5
    eta = 0.6
    M, _, _, _ = confidence_preserving_matrix(
        edge_intervals, mask, component_weights, theta, lam
    )
    attribute_weights = np.arange(1, m + 1, dtype=float)
    attribute_weights /= attribute_weights.sum()

    # The benchmark objective is fixed before ranking: 75% propagated latent
    # performance and 25% propagated certainty, plus small measurement noise.
    latent_performance = propagate(latent, M, eta)
    latent_greyness = propagate(g, M, eta)
    target = 0.75 * (latent_performance @ attribute_weights)
    target += 0.25 * ((1.0 - latent_greyness) @ attribute_weights)
    target += rng.normal(0.0, 0.005, size=n)

    _, _, grey_topsis = topsis(P, g, attribute_weights)
    conditional = row_stochastic_from_strength(strength, mask)
    fuzzy_support = propagate(P, conditional, eta)
    _, _, fuzzy_graph = topsis(
        fuzzy_support, np.zeros_like(g), attribute_weights, include_greyness=False
    )
    _, _, ggg = topsis(
        propagate(P, M, eta), propagate(g, M, eta), attribute_weights
    )

    scores = {
        "Grey TOPSIS": grey_topsis,
        "Fuzzy-graph one-step MADM": fuzzy_graph,
        "GGG-MADM": ggg,
    }
    return {
        method: {
            "spearman_rho": spearman(score, target),
            "kendall_tau_b": kendall_tau_b(score, target),
            "ndcg_top_10pct": ndcg_at_fraction(score, target, 0.10),
        }
        for method, score in scores.items()
    }


def controlled_interaction_experiment() -> None:
    replications = 30
    first_seed = 3000
    all_runs = [controlled_interaction_run(first_seed + r) for r in range(replications)]
    replication_rows = []
    for r, run in enumerate(all_runs):
        for method, metrics in run.items():
            replication_rows.append(
                {
                    "replication": r + 1,
                    "seed": first_seed + r,
                    "method": method,
                    **{name: f"{value:.6f}" for name, value in metrics.items()},
                }
            )
    write_csv(RESULTS / "controlled_interaction_replications.csv", replication_rows)

    methods = list(all_runs[0])
    metrics = list(all_runs[0][methods[0]])
    summary_rows = []
    for method in methods:
        row = {"method": method, "replications": replications}
        for metric in metrics:
            values = np.array([run[method][metric] for run in all_runs])
            row[f"mean_{metric}"] = f"{values.mean():.6f}"
            row[f"sd_{metric}"] = f"{values.std(ddof=1):.6f}"
        summary_rows.append(row)
    write_csv(RESULTS / "controlled_interaction_summary.csv", summary_rows)

    contrast_rows = []
    for baseline in ["Grey TOPSIS", "Fuzzy-graph one-step MADM"]:
        for metric in metrics:
            differences = np.array(
                [run["GGG-MADM"][metric] - run[baseline][metric] for run in all_runs]
            )
            half_width = 1.96 * differences.std(ddof=1) / math.sqrt(replications)
            contrast_rows.append(
                {
                    "contrast": f"GGG-MADM minus {baseline}",
                    "metric": metric,
                    "mean_difference": f"{differences.mean():.6f}",
                    "normal_95pct_ci_low": f"{differences.mean() - half_width:.6f}",
                    "normal_95pct_ci_high": f"{differences.mean() + half_width:.6f}",
                    "positive_replications": int(np.sum(differences > 0)),
                    "replications": replications,
                }
            )
    write_csv(RESULTS / "controlled_interaction_contrasts.csv", contrast_rows)
    write_csv(
        RESULTS / "controlled_interaction_design.csv",
        [
            {
                "alternatives_per_replication": 600,
                "attributes": 8,
                "replications": replications,
                "seed_range": "3000-3029",
                "vertex_components": 2,
                "vertex_half_span_distribution": "Uniform(0.02,0.10)",
                "component_weights": "(0.5,0.5)",
                "graph": "8-cycle plus four opposite-node chords (12 edges)",
                "theta": 0.5,
                "lambda": 0.5,
                "eta": 0.6,
                "target": "0.75 propagated latent performance + 0.25 propagated certainty",
                "target_noise_sd": 0.005,
            }
        ],
    )


# ---------------------------------------------------------------------------
# Public UCI Wine Quality validation


@dataclass
class WineData:
    feature_names: list[str]
    X_cal: np.ndarray
    y_cal: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    directions: np.ndarray
    weights: np.ndarray


def load_wine() -> WineData:
    with DATA_FILE.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter=";")
        header = next(reader)
        data = np.array([[float(v) for v in row] for row in reader], dtype=float)
    X, y = data[:, :-1], data[:, -1]
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(X))
    cut = int(round(0.70 * len(X)))
    cal_i, test_i = indices[:cut], indices[cut:]
    X_cal_raw, X_test_raw = X[cal_i], X[test_i]
    y_cal, y_test = y[cal_i], y[test_i]
    lo = X_cal_raw.min(axis=0)
    hi = X_cal_raw.max(axis=0)
    scale = np.where(hi > lo, hi - lo, 1.0)
    X_cal = np.clip((X_cal_raw - lo) / scale, 0.0, 1.0)
    X_test = np.clip((X_test_raw - lo) / scale, 0.0, 1.0)
    signed_corr = np.array([spearman(X_cal[:, j], y_cal) for j in range(X.shape[1])])
    directions = np.where(signed_corr >= 0, 1.0, -1.0)
    X_cal = np.where(directions > 0, X_cal, 1.0 - X_cal)
    X_test = np.where(directions > 0, X_test, 1.0 - X_test)
    weights = np.abs(signed_corr)
    weights = weights / weights.sum()
    return WineData(header[:-1], X_cal, y_cal, X_test, y_test, directions, weights)


def absolute_correlation(X: np.ndarray) -> np.ndarray:
    m = X.shape[1]
    out = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            out[i, j] = out[j, i] = abs(pearson(X[:, i], X[:, j]))
    return out


def maximum_spanning_tree(weights: np.ndarray) -> np.ndarray:
    m = weights.shape[0]
    mask = np.zeros((m, m), dtype=float)
    in_tree = {0}
    while len(in_tree) < m:
        best = None
        for i in in_tree:
            for j in range(m):
                if j in in_tree or i == j:
                    continue
                candidate = (weights[i, j], i, j)
                if best is None or candidate > best:
                    best = candidate
        if best is None:
            raise RuntimeError("Could not construct spanning tree")
        _, i, j = best
        mask[i, j] = mask[j, i] = 1.0
        in_tree.add(j)
    return mask


def topology_masks(corr: np.ndarray) -> dict[str, np.ndarray]:
    m = corr.shape[0]
    complete = np.ones((m, m)) - np.eye(m)
    threshold = ((corr >= 0.25).astype(float)) * complete
    mst = maximum_spanning_tree(corr)
    ring = np.zeros((m, m), dtype=float)
    for i in range(m):
        j = (i + 1) % m
        ring[i, j] = ring[j, i] = 1.0
    degree = (corr * complete).sum(axis=1)
    center = int(np.argmax(degree))
    star = np.zeros((m, m), dtype=float)
    for j in range(m):
        if j != center:
            star[center, j] = star[j, center] = 1.0
    return {
        "complete": complete,
        "correlation_threshold_0.25": threshold,
        "maximum_spanning_tree": mst,
        "ring": ring,
        "star": star,
    }


def bootstrap_edge_intervals(X: np.ndarray, rng: np.random.Generator, n_boot=200) -> np.ndarray:
    n, m = X.shape
    values = np.zeros((n_boot, m, m), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values[b] = absolute_correlation(X[idx])
    low = np.quantile(values, 0.10, axis=0)
    high = np.quantile(values, 0.90, axis=0)
    intervals = np.zeros((m, m, 1, 2), dtype=float)
    intervals[:, :, 0, 0] = low
    intervals[:, :, 0, 1] = high
    return intervals


def vertex_interval_representation(X: np.ndarray, half_width=0.01) -> tuple[np.ndarray, np.ndarray]:
    low = np.clip(X - half_width, 0.0, 1.0)
    high = np.clip(X + half_width, 0.0, 1.0)
    intervals = np.stack([low, high], axis=-1)[..., None, :]
    P = aggregate_support(intervals.mean(axis=-1), np.array([1.0]), exponent=1.0)
    g = span_greyness(intervals)
    return P, g


def row_stochastic_from_strength(strength: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = np.asarray(strength) * mask
    np.fill_diagonal(a, 0.0)
    out = np.zeros_like(a)
    for i in range(len(a)):
        s = a[i].sum()
        if s > 0:
            out[i] = a[i] / s
        else:
            out[i, i] = 1.0
    return out


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    m = P.shape[0]
    v = np.full(m, 1.0 / m)
    # A small teleport term makes disconnected topology comparisons well defined.
    Q = 0.95 * P + 0.05 * np.ones_like(P) / m
    for _ in range(10000):
        new = v @ Q
        if np.max(np.abs(new - v)) < 1e-14:
            break
        v = new
    return v / v.sum()


def dematel_prominence(strength: np.ndarray, mask: np.ndarray) -> np.ndarray:
    A = np.asarray(strength) * mask
    np.fill_diagonal(A, 0.0)
    norm = max(A.sum(axis=1).max(), A.sum(axis=0).max())
    if norm <= 0:
        return np.full(len(A), 1.0 / len(A))
    N = 0.95 * A / norm
    T = N @ np.linalg.inv(np.eye(len(A)) - N)
    prominence = T.sum(axis=1) + T.sum(axis=0)
    return prominence / prominence.sum()


def evaluate_scores(method: str, scores: np.ndarray, y: np.ndarray) -> dict:
    return {
        "method": method,
        "spearman_rho": f"{spearman(scores, y):.6f}",
        "kendall_tau_b": f"{kendall_tau_b(scores, y):.6f}",
        "ndcg_top_10pct": f"{ndcg_at_fraction(scores, y, 0.10):.6f}",
    }


def wine_experiments() -> None:
    data = load_wine()
    corr = absolute_correlation(data.X_cal)
    masks = topology_masks(corr)
    rng = np.random.default_rng(SEED)
    edge_intervals = bootstrap_edge_intervals(data.X_cal, rng, n_boot=200)
    P, g = vertex_interval_representation(data.X_test)
    nominal_mask = masks["correlation_threshold_0.25"]
    M, _, c, _ = confidence_preserving_matrix(
        edge_intervals, nominal_mask, np.array([1.0]), theta=0.5, lam=0.5
    )

    benchmark_rows = []
    _, _, score = topsis(P, g, data.weights)
    benchmark_rows.append(evaluate_scores("Grey TOPSIS", score, data.y_test))

    dematel_w = dematel_prominence(c, nominal_mask)
    dematel_w = data.weights * dematel_w
    dematel_w /= dematel_w.sum()
    _, _, score = topsis(P, g, dematel_w)
    benchmark_rows.append(evaluate_scores("Grey DEMATEL-TOPSIS", score, data.y_test))

    conditional = row_stochastic_from_strength(c, nominal_mask)
    anp_w = stationary_distribution(conditional)
    anp_w = data.weights * anp_w
    anp_w /= anp_w.sum()
    _, _, score = topsis(P, g, anp_w)
    benchmark_rows.append(evaluate_scores("ANP-weighted grey TOPSIS", score, data.y_test))

    P_fuzzy = propagate(P, conditional, eta=0.6)
    _, _, score = topsis(P_fuzzy, np.zeros_like(g), data.weights, include_greyness=False)
    benchmark_rows.append(evaluate_scores("Fuzzy graph one-step MADM", score, data.y_test))

    Pp, gp = propagate(P, M, 0.6), propagate(g, M, 0.6)
    _, _, ggg_score = topsis(Pp, gp, data.weights)
    benchmark_rows.append(evaluate_scores("GGG-MADM", ggg_score, data.y_test))
    write_csv(RESULTS / "realdata_benchmarks.csv", benchmark_rows)

    feature_rows = []
    signed = np.array([spearman(data.X_cal[:, j], data.y_cal) for j in range(data.X_cal.shape[1])])
    for j, name in enumerate(data.feature_names):
        feature_rows.append(
            {
                "attribute": name,
                "benefit_after_orientation": "yes",
                "original_direction": "benefit" if data.directions[j] > 0 else "cost",
                "calibration_spearman_after_orientation": f"{signed[j]:.6f}",
                "attribute_weight": f"{data.weights[j]:.6f}",
            }
        )
    write_csv(RESULTS / "realdata_attribute_design.csv", feature_rows)

    topology_rows = []
    topology_scores = {}
    for name, mask in masks.items():
        M_top, _, _, _ = confidence_preserving_matrix(
            edge_intervals, mask, np.array([1.0]), theta=0.5, lam=0.5
        )
        P_top = propagate(P, M_top, 0.6)
        g_top = propagate(g, M_top, 0.6)
        _, _, score = topsis(P_top, g_top, data.weights)
        topology_scores[name] = score
        topology_rows.append(
            {
                "topology": name,
                "edges": int(np.sum(mask) // 2),
                "spearman_rho": f"{spearman(score, data.y_test):.6f}",
                "kendall_tau_b": f"{kendall_tau_b(score, data.y_test):.6f}",
                "ndcg_top_10pct": f"{ndcg_at_fraction(score, data.y_test):.6f}",
            }
        )
    write_csv(RESULTS / "realdata_topologies.csv", topology_rows)

    full_score = topology_scores["correlation_threshold_0.25"]
    reversal_rows = []
    rng = np.random.default_rng(SEED + 1)
    taus = []
    reversal_rates = []
    for _ in range(100):
        idx = np.sort(rng.choice(len(P), size=int(round(0.80 * len(P))), replace=False))
        _, _, sub_score = topsis(Pp[idx], gp[idx], data.weights)
        tau = kendall_tau_b(full_score[idx], sub_score)
        taus.append(tau)
        # With no score ties in the method output, discordant pair share is (1-tau)/2.
        reversal_rates.append((1.0 - tau) / 2.0)
    reversal_rows.append(
        {
            "test": "100 random 80% alternative subsets",
            "mean_kendall_tau": f"{np.mean(taus):.6f}",
            "minimum_kendall_tau": f"{np.min(taus):.6f}",
            "mean_pairwise_reversal_rate": f"{np.mean(reversal_rates):.6f}",
            "maximum_pairwise_reversal_rate": f"{np.max(reversal_rates):.6f}",
        }
    )
    write_csv(RESULTS / "realdata_rank_reversal.csv", reversal_rows)

    # Runtime scaling: same 11 attributes and graph, median of five runs.
    runtime_rows = []
    for n in [100, 400, 800, 1599, 5000]:
        timings = []
        repeats = int(math.ceil(n / len(P)))
        P_scaled = np.tile(P, (repeats, 1))[:n]
        g_scaled = np.tile(g, (repeats, 1))[:n]
        for _ in range(5):
            t0 = time.perf_counter()
            Pn, gn = P_scaled, g_scaled
            Pn = propagate(Pn, M, 0.6)
            gn = propagate(gn, M, 0.6)
            topsis(Pn, gn, data.weights)
            timings.append((time.perf_counter() - t0) * 1000.0)
        runtime_rows.append(
            {
                "alternatives_n": n,
                "attributes_m": P.shape[1],
                "median_runtime_ms": f"{np.median(timings):.6f}",
            }
        )
    write_csv(RESULTS / "runtime_scaling.csv", runtime_rows)

    write_csv(
        RESULTS / "realdata_design.csv",
        [
            {
                "dataset": "UCI Wine Quality red wine",
                "total_rows": len(data.X_cal) + len(data.X_test),
                "calibration_rows": len(data.X_cal),
                "holdout_rows": len(data.X_test),
                "attributes": len(data.feature_names),
                "split_seed": SEED,
                "nominal_topology": "absolute-correlation threshold 0.25",
                "vertex_interval_half_width": 0.01,
                "edge_interval": "bootstrap 10th-90th percentile, 200 resamples",
                "edge_association": "absolute Pearson correlation",
                "normalization": "calibration min-max; holdout clipped to [0,1]",
                "attribute_direction": "sign of calibration Spearman correlation with quality",
                "attribute_weight": "normalized absolute calibration Spearman correlation",
                "theta": 0.5,
                "lambda": 0.5,
                "eta": 0.6,
                "ring_order": "original UCI column order",
                "star_center": "largest absolute-correlation weighted degree",
                "ndcg_cutoff": "ceil(0.10*n)",
                "ndcg_gain": "2^relevance-1 after subtracting minimum quality",
                "dematel_normalization": "N=0.95*A/max(max row sum,max column sum)",
                "dematel_condition": "spectral radius below 1 by construction",
                "anp_stationary": "0.95 conditional graph + 0.05 uniform teleportation",
                "runtime_repeats": 5,
                "runtime_n5000": "deterministic tiling of holdout rows",
                "runtime_cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                "runtime_os": platform.platform(),
                "python_version": sys.version.split()[0],
                "numpy_version": np.__version__,
            }
        ],
    )


def self_checks() -> None:
    # Same boundaries but different internal gaps: same span, distinct support/gap.
    a = np.array([[[0.2, 0.4], [0.6, 0.8]]])
    b = np.array([[[0.2, 0.3], [0.7, 0.8]]])
    assert np.allclose(span_greyness(a), span_greyness(b))
    pa = aggregate_support(a.mean(axis=-1), np.array([0.5, 0.5]))
    pb = aggregate_support(b.mean(axis=-1), np.array([0.5, 0.5]))
    assert not np.allclose(pa, pb)
    assert not np.allclose(union_gap_ratio(a), union_gap_ratio(b))

    # Uniform confidence penalties do not cancel in M: they move mass to diagonal.
    e = np.zeros((3, 3, 1, 2))
    mask = np.ones((3, 3)) - np.eye(3)
    e[..., 0, 0] = 0.4
    e[..., 0, 1] = 0.6
    m0, p0, _, _ = confidence_preserving_matrix(e, mask, np.array([1.0]), 0.5, 0.0)
    m1, p1, _, _ = confidence_preserving_matrix(e, mask, np.array([1.0]), 0.5, 1.0)
    assert np.allclose(p0, p1)  # conditional proportions cancel
    assert not np.allclose(m0, m1)  # uncertainty changes retained interaction mass
    assert np.all(np.diag(m1) > np.diag(m0))

    # Zero denominator fallback and zero-distance closeness fallback.
    zero_e = np.zeros((2, 2, 1, 2))
    M, _, _, _ = confidence_preserving_matrix(zero_e, np.zeros((2, 2)), np.array([1.0]), 0.5, 0.5)
    assert np.allclose(M, np.eye(2))
    _, _, cc = topsis(np.ones((3, 2)), np.zeros((3, 2)), np.array([0.5, 0.5]))
    assert np.allclose(cc, 0.5)


def main() -> None:
    self_checks()
    example_experiments()
    controlled_interaction_experiment()
    wine_experiments()
    print(f"Wrote results to {RESULTS}")


if __name__ == "__main__":
    main()
