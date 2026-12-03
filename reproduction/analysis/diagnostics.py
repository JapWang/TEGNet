"""Sensitivity, ablation, mechanism examples and runtime controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import itertools
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from benchmark import (
    DEFAULT, RESULTS, FastHSIC, HeteroskedasticCausalInferer, STRREngine,
    budget_weights, evaluate, fit_teg, normalize, read_simulated,
)


SUBSETS = [("HSC", 1), ("HSC", 4), ("HSC", 7), ("dyn-LL", 1), ("dyn-LL", 2), ("dyn-LL", 6)]
ABLAT = ["full", "neutral direction score", "no conditioning",
         "no scale normalization", "no STRR selection"]
SENSITIVITY = {
    "ebic_gamma": [0.5, 1.0, 1.5, 2.0],
    "knn_k": [15, 25, 40],
    "poly_degree": [1, 2],
}


def one_control(task):
    group, dataset, rep, variant, variable, value = task
    raw, truth, identifier = read_simulated(dataset, rep, "clean")
    x = normalize(raw)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        config = DEFAULT | ({variable: value} if variable else {})
        w, _, _, times = fit_teg(x, variant, config)
    ref = truth.to_numpy()
    mask = ~np.eye(len(ref), dtype=bool)
    k = int((ref[mask] != 0).sum())
    budget = budget_weights(w.to_numpy(), k, mask)
    budget = pd.DataFrame(budget, index=w.index, columns=w.columns)
    print(group, identifier, variable or variant, value, flush=True)
    return [
        {"group": group, "dataset": dataset, "identifier": identifier,
         "replicate": rep, "variant": variant, "variable": variable, "value": value,
         "protocol": protocol, **times, **evaluate(truth, result, True)}
        for protocol, result in (("native", w), ("oracle", budget))
    ]


def control_tasks():
    for dataset, rep in SUBSETS:
        for variant in ABLAT:
            yield "ablation", dataset, rep, variant, "", None
        for parameter, values in SENSITIVITY.items():
            for value in values:
                yield "sensitivity", dataset, rep, "full", parameter, value


def mechanism():
    records = []
    inferer = FastHSIC(**DEFAULT)
    for seed in range(1001, 1041):
        rng = np.random.default_rng(seed)
        n = 500
        for design in ("single edge", "latent common cause"):
            z = rng.beta(2, 5, n)
            first, second = rng.normal(size=(2, n))
            if design == "single edge":
                x, y = z, -1.5 * z + (0.10 + 0.9 * z) * second
            else:
                x = z + 0.15 * first
                y = -1.5 * z + (0.10 + 0.9 * z) * second
            np.random.seed(seed)
            forward = inferer._compute_hsic(x, inferer._normalize_variance(x, y))
            reverse = inferer._compute_hsic(y, inferer._normalize_variance(y, x))
            records.append({"design": design, "seed": seed, "n": n,
                            "hsic_forward": forward, "hsic_reverse": reverse,
                            "reverse_minus_forward": reverse - forward,
                            "direction_score": reverse / (forward + reverse)})
    pd.DataFrame(records).to_csv(RESULTS / "mechanism.csv", index=False)


def case_plot_data():
    data, _, _ = read_simulated("HSC", 1, "clean")
    x = normalize(data)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, pi, inferer, _ = fit_teg(x)
    first, second = "Gata1", "Pu1"
    i, j = (x.columns.get_loc(g) for g in (first, second))
    neighborhood = np.flatnonzero(inferer.skeleton_[i] | inferer.skeleton_[j])
    neighborhood = neighborhood[(neighborhood != i) & (neighborhood != j)]
    z = x.iloc[:, neighborhood].to_numpy()
    pair = pd.DataFrame(index=x.index)
    for gene in (first, second):
        obs = x[gene].to_numpy()
        pair[gene] = obs
        pair[gene + "_partial"] = obs - RidgeCV(cv=5).fit(z, obs).predict(z)
    np.random.seed(42)
    pair["Pu1_residual_given_Gata1"] = inferer._normalize_variance(
        pair["Gata1_partial"].to_numpy(), pair["Pu1_partial"].to_numpy())
    pair["Gata1_residual_given_Pu1"] = inferer._normalize_variance(
        pair["Pu1_partial"].to_numpy(), pair["Gata1_partial"].to_numpy())
    pair.to_csv(RESULTS / "gata1_pu1_panel.csv", index=False)


def timing():
    rows = []
    for dataset, rep, n in itertools.product(["HSC", "dyn-LL"], (1, 2, 3), (250, 500, 1000, 2000)):
        raw, _, identity = read_simulated(dataset, rep, "clean")
        index = np.random.default_rng(5000 + rep).permutation(len(raw))[:n]
        x = normalize(raw.iloc[index])
        with redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, measures = fit_teg(x)
        rows.append({"dataset": dataset, "replicate": rep, "id": identity, "n": n,
                     "m": x.shape[1], **measures})
        print("runtime", dataset, rep, n, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "timing.csv", index=False)


def equivalence():
    rows = []
    for dataset, rep, n in [("HSC", 1, 500), ("dyn-LL", 1, 500)]:
        raw, _, identity = read_simulated(dataset, rep, "clean")
        x = normalize(raw.iloc[:n])
        slow = HeteroskedasticCausalInferer(**DEFAULT)
        with redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = perf_counter()
            pi_old = slow.fit_transform(x)
            w_old = STRREngine().fit_transform(x, pi_old)
            seconds_old = perf_counter() - start
            start = perf_counter()
            w_new, pi_new, fast, _ = fit_teg(x)
            seconds_new = perf_counter() - start
        row = {"id": identity, "n": n, "old_seconds": seconds_old, "new_seconds": seconds_new}
        for key, first, second in [
            ("hsic", slow.hsic_matrix_, fast.hsic_matrix_), ("pi", pi_old, pi_new), ("w", w_old, w_new),
        ]:
            row[key + "_max_abs_delta"] = float(np.max(np.abs(np.asarray(first) - np.asarray(second))))
            np.testing.assert_allclose(first, second, atol=1e-10, rtol=1e-10)
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "equivalence.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["controls", "timing", "equivalence", "mechanism"])
    parser.add_argument("--workers", type=int, default=2)
    command = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if command.group == "controls":
        with ProcessPoolExecutor(max_workers=command.workers) as pool:
            output = list(pool.map(one_control, control_tasks()))
        pd.DataFrame([row for result in output for row in result]).to_csv(
            RESULTS / "controls.csv", index=False)
    elif command.group == "mechanism":
        mechanism()
        case_plot_data()
    elif command.group == "timing":
        timing()
    else:
        equivalence()


if __name__ == "__main__":
    main()
