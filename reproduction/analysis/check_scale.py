"""Matched scale ablation and diagnostics for the published benchmark inputs."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import os
import sys
import warnings
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parents[1] / 'Revision_CBAC-D-26-04814' / 'analysis'
sys.path.insert(0, str(LEGACY if LEGACY.is_dir() else HERE))
from benchmark import DEFAULT, EDGE_FLOOR, FastHSIC, RESULTS, STRREngine, budget_weights, evaluate, fit_teg, normalize, read_simulated

import numpy as np
import pandas as pd


class ScaleAudit(FastHSIC):
    def __init__(self, **config):
        super().__init__(**config)
        self.scales = []

    def _normalize_variance(self, x, y):
        clip = np.clip

        def log_floor(values, lower, upper, *args, **kwargs):
            if lower == 1e-8 and upper is None:
                safe = clip(values, lower, upper)
                self.scales.append((float(np.mean(values <= lower)), float(np.median(safe)),
                                    float(np.quantile(safe, .9) / np.quantile(safe, .1))))
            return clip(values, lower, upper, *args, **kwargs)

        with patch('HeteroskedasticCausalInferer.np.clip', log_floor):
            return super()._normalize_variance(x, y)


def run(task):
    dataset, replicate = task
    expression, truth, ident = read_simulated(dataset, replicate, 'clean')
    x = normalize(expression)
    full = ScaleAudit(**DEFAULT)
    with redirect_stdout(StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pi = full.fit_transform(x)
        w = STRREngine(n_threshold_paths=50).fit_transform(x, pi)
        no_w, no_pi, no, _ = fit_teg(x, 'no scale normalization')
    stored = pd.read_csv(RESULTS/'raw'/dataset/ident/'TEG-Net.csv', index_col=0)
    np.testing.assert_allclose(w, stored, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(full.skeleton_, no.skeleton_)
    ref = truth.to_numpy()
    eval_mask = ~np.eye(len(ref), dtype=bool)
    tests = np.logical_and(ref != 0, ref.T == 0) & eval_mask
    k = (ref[eval_mask] != 0).sum()
    result = []
    for variant, weights, scores in [('full', w, pi), ('no_scale', no_w, no_pi)]:
        scores = scores.to_numpy()
        supported = tests & ((scores + scores.T) > 0)
        winners = supported & (scores > scores.T)
        ties = supported & (scores == scores.T)
        top = pd.DataFrame(budget_weights(weights.to_numpy(), k, eval_mask), index=w.index, columns=w.columns)
        for protocol, value in [('native', weights), ('oracle', top)]:
            result.append({'dataset': dataset, 'replicate': replicate, 'variant': variant, 'protocol': protocol,
                           'pi_correct': int(winners.sum()), 'pi_tied': int(ties.sum()), 'pi_supported': int(supported.sum()),
                           **evaluate(truth, value, True)})
    assert len(full.scales) == full.skeleton_.sum()
    calls = np.abs(w.to_numpy()) > EDGE_FLOOR
    no_calls = np.abs(no_w.to_numpy()) > EDGE_FLOOR
    finite = np.asarray(full.scales)
    diagnosis = {'dataset': dataset, 'replicate': replicate, 'directional_fits': len(finite),
                 'fits_with_floor': int(np.count_nonzero(finite[:, 0])),
                 'floored_fraction': float(np.mean(finite[:, 0])), 'max_fit_floored_fraction': float(max(finite[:, 0])),
                 'median_q90_q10_scale_variance_ratio': float(np.median(finite[:, 2])),
                 'native_support_differences': int((calls ^ no_calls).sum()),
                 'native_sign_differences_on_shared_support': int(((np.sign(w) != np.sign(no_w)).to_numpy() & calls & no_calls).sum())}
    matrix = pd.DataFrame(np.column_stack((w.to_numpy().ravel(), no_w.to_numpy().ravel(),
                                           pi.to_numpy().ravel(), no_pi.to_numpy().ravel(), ref.ravel())),
                          index=pd.MultiIndex.from_product((w.index, w.columns), names=['target','source']),
                          columns=['full','no_scale','pi_full','pi_no_scale','truth'])
    raw_dir = HERE.parent/'results'/'scale_edge_scores'
    raw_dir.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(raw_dir/f'{ident}.csv')
    print(ident, flush=True)
    return result, diagnosis


if __name__ == '__main__':
    tasks = [(dataset, rep) for rep in range(1, 11) for dataset in ('HSC', 'dyn-LL')]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as executor:
        results = list(executor.map(run, tasks))
    final = HERE.parent/'results'
    pd.DataFrame([r for rows, _ in results for r in rows]).to_csv(final/'scale_ablation.csv', index=False)
    pd.DataFrame([d for _, d in results]).to_csv(final/'scale_diagnostics.csv', index=False)
