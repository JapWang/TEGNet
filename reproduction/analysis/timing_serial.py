"""Run the locked revision's timing protocol in a dedicated serial process."""
from pathlib import Path
import argparse
from contextlib import redirect_stdout
import io
import json
import os
import platform
import subprocess
import sys
from time import perf_counter
import warnings


HERE = Path(__file__).resolve().parent
import benchmark
import diagnostics
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits


def processor():
    fallback = os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor()
    if platform.system() != "Windows":
        return fallback
    cmd = r"(Get-ItemProperty 'Registry::HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0').ProcessorNameString"
    result = subprocess.run(['powershell', '-NoProfile', '-Command', cmd], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else fallback


def baseline_times(output):
    rows = []
    for dataset in ('HSC', 'dyn-LL'):
        for replicate in (1, 2, 3):
            raw, _, identity = benchmark.read_simulated(dataset, replicate, 'clean')
            idx = np.random.default_rng(5000 + replicate).permutation(len(raw))
            x = benchmark.normalize(raw.iloc[idx])
            with redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                start = perf_counter()
                tree = benchmark.tree_fit(x, 'GENIE3')
                forest = perf_counter() - start
                start = perf_counter()
                tree * np.sign(x.corr().fillna(0))
                corr_sign = perf_counter() - start
                start = perf_counter()
                benchmark.tree_fit(x, 'GRNBoost2')
                boost = perf_counter() - start
                start = perf_counter()
                benchmark.DirectLiNGAM(random_state=benchmark.SEED).fit(x.to_numpy()).adjacency_matrix_
                lingam = perf_counter() - start
                start = perf_counter()
                benchmark.notears_linear(x.to_numpy(), lambda1=.01, loss_type='l2',
                                        max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.0)
                note = perf_counter() - start
            for method, seconds in (('GENIE3', forest), ('GENIE3+CorrSign', forest+corr_sign),
                                    ('GRNBoost2', boost), ('DirectLiNGAM', lingam), ('NOTEARS', note)):
                rows.append(dict(dataset=dataset, replicate=replicate, id=identity, n=len(x),
                                 method=method, seconds=seconds))
            print('baseline timing', identity, flush=True)
    pd.DataFrame(rows).to_csv(output/'timing_baselines.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baselines', action='store_true')
    parser.add_argument('--output', type=Path, default=benchmark.RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostics.RESULTS = args.output
    with threadpool_limits(limits=1):
        host = dict(system=platform.platform(), processor=processor(), logical_processors=os.cpu_count(),
                    python=platform.python_version(), threadpools=threadpool_info())
        for entry in host['threadpools']:
            entry.pop('filepath', None)
        if args.baselines:
            (args.output / 'timing-baselines-host.json').write_text(json.dumps(host, indent=2), encoding='utf-8')
            baseline_times(args.output)
        else:
            (args.output / 'timing-host.json').write_text(json.dumps(host, indent=2), encoding='utf-8')
            diagnostics.timing()
