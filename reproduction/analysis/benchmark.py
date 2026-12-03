"""Re-run manuscript experiments from the published BEELINE inputs.

Starts are independent at the data-set level. Raw directed matrices use
target rows and source columns. Run this file with Python -B.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
import warnings
from zipfile import ZipFile

for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"

from arboreto.core import RF_KWARGS, SGBM_KWARGS, infer_partial_network
from lingam import DirectLiNGAM
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = HERE.parent / "source_data"
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE / "submitted_core"))

from HeteroskedasticCausalInferer import HeteroskedasticCausalInferer
from STRREngine import STRREngine
from vendor.notears_linear import notears_linear

METHODS = ["TEG-Net", "GENIE3", "GRNBoost2", "GENIE3+CorrSign", "DirectLiNGAM", "NOTEARS"]
UNSIGNED = {"GENIE3", "GRNBoost2"}
SEED = 42
EDGE_FLOOR = 1e-5
FIXED_K = 10
DEFAULT = {"knn_k": 25, "ebic_gamma": 1.5, "poly_degree": 1}


class FastHSIC(HeteroskedasticCausalInferer):
    """Exact centered-kernel contraction without multiplying by dense H."""

    def _compute_hsic(self, x, y):
        kernels = []
        for vector in (x, y):
            column = vector.reshape(-1, 1)
            distance = np.median(pdist(column, "sqeuclidean"))
            scale = distance if distance > 1e-8 else 1.0
            kernels.append(rbf_kernel(column, gamma=0.5 / scale))
        left, right = kernels
        n = len(x)
        left_sum = left.sum(axis=1)
        right_sum = right.sum(axis=1)
        product = np.einsum("ij,ij->", left, right)
        correction = 2 * (left_sum @ right_sum) / n
        grand_mean = left_sum.sum() * right_sum.sum() / n**2
        return max(0.0, float((product - correction + grand_mean) / (n - 1)**2))


class NoScale(FastHSIC):
    def _normalize_variance(self, x, y):
        column = x.reshape(-1, 1)
        return y - LinearRegression().fit(column, y).predict(column)


class NoConditioning:
    """Zero prediction for the separate nuisance regressions at d=1."""

    def __init__(self, **kwargs):
        pass

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x))


def read_simulated(dataset, rep, condition):
    """Read only named members of the archived release."""
    if dataset == "HSC":
        identifier = f"HSC-2000-{rep}" + (f"-{condition[1:]}" if condition != "clean" else "")
        directory = f"Curated/HSC/{identifier}"
    else:
        identifier = f"{dataset}-2000-{rep}"
        directory = f"Synthetic/{dataset}/{identifier}"
    archive = DATA / "BEELINE-simulation-subset.zip"
    if not archive.exists():
        archive = DATA / "BEELINE-v2-full.zip"
    with ZipFile(archive) as source:
        prefix = f"BEELINE-data/inputs/{directory}/"
        expression = pd.read_csv(io.BytesIO(source.read(prefix + "ExpressionData.csv")), index_col=0).T
        edges = pd.read_csv(io.BytesIO(source.read(prefix + "refNetwork.csv")))
    expression = expression.reindex(sorted(expression.columns, key=str.casefold), axis=1)
    genes = expression.columns
    truth = pd.DataFrame(0, index=genes, columns=genes)
    for source, target, kind in edges.iloc[:, :3].itertuples(index=False, name=None):
        if source in genes and target in genes:
            truth.loc[target, source] = {"+": 1, "-": -1}[kind]
    return expression, truth, identifier


def normalize(expression):
    values = expression.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Benchmark input must contain finite entries.")
    return pd.DataFrame(MinMaxScaler().fit_transform(np.clip(values, 0, None)),
                        index=expression.index, columns=expression.columns)


def fit_teg(x, variant="full", config=None):
    engine_type = NoScale if variant == "no scale normalization" else FastHSIC
    engine = engine_type(**(config or DEFAULT))
    start = perf_counter()
    if variant == "no conditioning":
        with patch("HeteroskedasticCausalInferer.RidgeCV", NoConditioning):
            pi = engine.fit_transform(x)
    else:
        pi = engine.fit_transform(x)
    orientation_seconds = perf_counter() - start
    if variant == "neutral direction score":
        pi = pi.where(pi == 0, 0.5)
    stage = perf_counter()
    if variant == "no STRR selection":
        w = np.zeros_like(pi.to_numpy())
        for target in range(len(pi)):
            candidates = np.flatnonzero(pi.iloc[target].to_numpy() > 0)
            if len(candidates):
                ols = LinearRegression().fit(x.iloc[:, candidates], x.iloc[:, target])
                w[target, candidates] = ols.coef_ * pi.iloc[target, candidates]
        weights = pd.DataFrame(w, index=x.columns, columns=x.columns)
    else:
        weights = STRREngine(n_threshold_paths=50).fit_transform(x, pi)
    return weights, pi, engine, {
        "skeleton_edges": int(engine.skeleton_.sum() // 2),
        "skeleton_and_orientation_seconds": orientation_seconds,
        "reconstruction_seconds": perf_counter() - stage,
    }


def tree_fit(x, method):
    forest = method == "GENIE3"
    kind = "RF" if forest else "GBM"
    params = {**RF_KWARGS, "n_estimators": 200} if forest else SGBM_KWARGS
    weights = pd.DataFrame(0.0, index=x.columns, columns=x.columns)
    for target in x:
        links = infer_partial_network(kind, params, x.to_numpy(), x.columns.tolist(),
                                      target, x[target].to_numpy(), seed=SEED)
        weights.loc[target, links["TF"].tolist()] = links["importance"].to_numpy()
    return weights


def budget_weights(w, budget, mask):
    flat = w.ravel()
    eligible = np.flatnonzero(mask.ravel() & (np.abs(flat) > EDGE_FLOOR))
    order = np.lexsort((eligible, -np.abs(flat[eligible])))
    selected = eligible[order[:budget]]
    result = np.zeros_like(flat)
    result[selected] = flat[selected]
    return result.reshape(w.shape)


def evaluate(truth, weights, signed, mask=None):
    ref = truth.to_numpy()
    w = weights.to_numpy().copy()
    if mask is None:
        mask = ~np.eye(len(ref), dtype=bool)
    y = ref[mask]
    s = w[mask]
    pos = y != 0
    hits = np.abs(s) > EDGE_FLOOR
    tp = pos & hits
    right_sign = tp & (np.sign(s) == np.sign(y))
    metric = {
        "ap": average_precision_score(pos, np.abs(s)),
        "auroc": roc_auc_score(pos, np.abs(s)),
        "f1": f1_score(pos, hits, zero_division=0),
        "mcc": matthews_corrcoef(pos, hits),
        "tp": int(tp.sum()),
        "fp": int((~pos & hits).sum()),
        "fn": int((pos & ~hits).sum()),
        "edges": int(hits.sum()),
        "signed_tp": int(right_sign.sum()) if signed else np.nan,
        "sign_accuracy": float(right_sign.sum() / tp.sum()) if signed and tp.any() else np.nan,
        "signed_recall": float(right_sign.sum() / pos.sum()) if signed else np.nan,
    }
    if signed:
        signed_y = np.concatenate([y > 0, y < 0])
        signed_scores = np.concatenate([np.maximum(s, 0), np.maximum(-s, 0)])
        metric["signed_ap"] = average_precision_score(signed_y, signed_scores)
        predictions = (np.abs(w) > EDGE_FLOOR) & mask
        exactly_one_truth = (ref != 0) & (ref.T == 0) & mask & mask.T
        exactly_one_prediction = predictions ^ predictions.T
        evaluated = exactly_one_truth & exactly_one_prediction
        metric.update(
            direction_correct=int((evaluated & predictions).sum()),
            direction_evaluable=int(evaluated.sum()),
            direction_truth_pairs=int(exactly_one_truth.sum()),
            direction_both=int((exactly_one_truth & predictions & predictions.T).sum()),
            direction_neither=int((exactly_one_truth & ~predictions & ~predictions.T).sum()),
        )
    return metric


def run_case(case):
    dataset, rep, condition = case
    raw, truth, label = read_simulated(dataset, rep, condition)
    x = normalize(raw)
    return run_panel(dataset, rep, condition, label, raw, x, truth)


def run_panel(dataset, rep, condition, label, raw, x, truth, eligible_sources=None):
    genes = x.columns
    mask = ~np.eye(len(genes), dtype=bool)
    simulated = eligible_sources is None
    if eligible_sources is not None:
        mask &= np.tile(genes.isin(eligible_sources), (len(genes), 1))
    true_k = int((truth.to_numpy()[mask] != 0).sum())
    location = RESULTS / "raw" / dataset / label
    location.mkdir(parents=True, exist_ok=True)
    truth.to_csv(location / "truth.csv")
    records, failures = [], []
    tree = None
    for method in METHODS:
        start = perf_counter()
        extra = {}
        try:
            with redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if method == "TEG-Net":
                    w, pi, inferer, extra = fit_teg(x)
                    pi.to_csv(location / "direction_scores.csv")
                    pd.DataFrame(inferer.hsic_matrix_, index=genes, columns=genes).to_csv(location / "hsic_source_target.csv")
                elif method in UNSIGNED:
                    w = tree_fit(x, method)
                    if method == "GENIE3":
                        tree = w
                elif method == "GENIE3+CorrSign":
                    w = (tree if tree is not None else tree_fit(x, "GENIE3")) * np.sign(x.corr().fillna(0))
                elif method == "DirectLiNGAM":
                    weights = DirectLiNGAM(random_state=SEED).fit(x.to_numpy()).adjacency_matrix_
                    w = pd.DataFrame(weights, index=genes, columns=genes)
                else:
                    weights = notears_linear(x.to_numpy(), lambda1=0.01, loss_type="l2",
                                             max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.0)
                    w = pd.DataFrame(weights.T, index=genes, columns=genes)
            seconds = perf_counter() - start
            w.to_csv(location / (method + ".csv"))
            budgets = {"native": None, "fixed10": FIXED_K}
            if simulated:
                budgets["oracle"] = true_k
            for protocol, budget in budgets.items():
                matrix = w if budget is None else pd.DataFrame(
                    budget_weights(w.to_numpy(), budget, mask), index=genes, columns=genes)
                metrics = evaluate(truth, matrix, simulated and method not in UNSIGNED, mask)
                records.append({
                    "dataset": dataset, "replicate": rep, "condition": condition,
                    "identifier": label, "method": method, "protocol": protocol,
                    "n": len(x), "m": len(genes), "reference_edges": true_k,
                    "candidate_edges": int(mask.sum()), "zeros": float(np.mean(raw.to_numpy() == 0)),
                    "seconds": seconds, **extra, **metrics,
                })
        except Exception as error:
            failures.append({"identifier": label, "method": method, "error": repr(error)})
    if failures:
        print(label, failures, flush=True)
    pd.DataFrame(records).to_csv(location / "metrics.csv", index=False)
    (location / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(label, len(records), "metric rows", flush=True)
    return records, failures


def experiments():
    yield from (("HSC", i, q) for i in (1, 4, 7) for q in ("clean", "q50", "q70"))
    yield from (("dyn-LL", i, "clean") for i in (1, 2, 6))
    selected = {(name, i, q) for name, i, q in (
        [("HSC", i, q) for i in (1, 4, 7) for q in ("clean", "q50", "q70")] +
        [("dyn-LL", i, "clean") for i in (1, 2, 6)]
    )}
    all_cases = (
        [("HSC", i, q) for i in range(1, 11) for q in ("clean", "q50", "q70")] +
        [(name, i, "clean") for name in ("dyn-LL", "dyn-CY") for i in range(1, 11)]
    )
    yield from (case for case in all_cases if case not in selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    observed, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows, failures in pool.map(run_case, experiments()):
            observed.extend(rows)
            errors.extend(failures)
    pd.DataFrame(observed).to_csv(RESULTS / "simulated_metrics.csv", index=False)
    (RESULTS / "simulated_failures.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
