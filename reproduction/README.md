# TEG-Net benchmark reproduction

This code and the release asset reproduce the analyses for manuscript CBAC-D-26-04814. The release asset includes per-replicate metrics, ground-truth alignments, directed predictions, and the paired scale ablation. Predictor matrices are stored with target rows and source columns. The raw HSIC matrix uses source rows and target columns.

## Input data

Save [BEELINE-data.zip, version 2](https://zenodo.org/records/3466110) as `source_data/BEELINE-v2-full.zip` and [BEELINE-Networks-v3.zip](https://zenodo.org/records/3701939) as `source_data/BEELINE-Networks-v3.zip`. The MD5 checksums are `52581e7e27aa699310384238daac4751` and `a7dca84d302bb127bad962ae52815662`. The simulations in this archived input were checked against all 100 expression and reference members used in the analysis. Input matrices are downloaded separately from their public deposits. `source_data/provenance.json` records exact mouse HSPC source members, versions, checksums and seeds. See `analysis/analysis_protocol.md` for the primary and secondary comparisons.

## Run from this directory

Use Python 3.13.3 and `python -m pip install -r analysis/requirements-locked.txt`. Use a separate working copy if you want to retain the archived outputs during reruns.

1. `python -B analysis/benchmark.py --workers 4`
2. `python -B analysis/real_panel.py`
3. `python -B analysis/diagnostics.py controls`, `python -B analysis/diagnostics.py mechanism`, `python -B analysis/diagnostics.py equivalence`, and `python -B analysis/diagnostics.py timing`
4. `python -B analysis/check_scale.py`
5. `python -B analysis/report_results.py` and `python -B analysis/final_figures.py`

The scale analysis retains the regression mean model and skips division by the fitted conditional standard deviation in the no-scale variant. `scale_ablation.csv` records scores by operating point, `scale_diagnostics.csv` records floor use and support checks, and `scale_edge_scores/` includes both score matrices and aligned reference labels. `orientation_counts.csv` separates correct-only, wrong-only, both, and neither. `dropout_top26_summary.csv` gives the 10-replicate Top-26 summary. A baseline without sign estimates has no signed AP or sign accuracy.

The TEG-Net source uses the repository MIT license. The bundled upstream NOTEARS implementation retains its Apache-2.0 terms in `analysis/vendor/`.

## Serial timing follow-up

Run `python -B analysis/timing_serial.py` for the three nested TEG-Net traces per circuit. Run `python -B analysis/timing_serial.py --baselines` for the 2,000-cell comparison. Run `python -B analysis/plot_timing.py` to render Fig. S3 from `results/timing.csv`. The companion archive supplies the measured timing CSVs and host metadata, plus the final workflow figure. The recorded timings and ranking evaluations use the same locked inference code.
