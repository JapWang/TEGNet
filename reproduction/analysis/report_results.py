"""Generate reproducible quantitative summaries and editable publication figures."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1] / "Figures"
RES = FIG.parent / "results"
METHODS = ["TEG-Net", "GENIE3", "GRNBoost2", "GENIE3+CorrSign", "DirectLiNGAM", "NOTEARS"]
COLORS = dict(zip(METHODS, ["#176D82", "#556075", "#9A6350", "#86529C", "#896713", "#3367A6"]))
GLYPHS = dict(zip(METHODS, ["o", "s", "^", "D", "P", "v"]))
TEG = COLORS["TEG-Net"]
BOOT = 20261203
EPS = 1e-5
plt.rcParams.update({
    "font.family": "Arial", "font.size": 13, "axes.labelsize": 14,
    "axes.titlesize": 14, "legend.fontsize": 13, "xtick.labelsize": 13,
    "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def paired_interval(delta):
    rng = np.random.default_rng(BOOT)
    boot = rng.choice(delta, size=(10_000, len(delta))).mean(axis=1)
    return np.quantile(boot, [0.025, 0.975])


def contrast(block, metric, comparator):
    p = block.pivot(index="replicate", columns="method", values=metric)
    delta = (p["TEG-Net"] - p[comparator]).dropna().to_numpy()
    if len(delta) < 2:
        return {}
    lo, hi = paired_interval(delta)
    perm = np.array(list(itertools.product((-1, 1), repeat=len(delta))))
    centered = perm @ delta / len(delta)
    pval = np.mean(np.abs(centered) >= abs(delta.mean()) - 1e-12)
    return dict(mean_difference=delta.mean(), lower=lo, upper=hi, n=len(delta), p_sign_flip=pval)


def table_inputs():
    sim = pd.read_csv(RES / "simulated_metrics.csv")
    real = pd.read_csv(RES / "real_metrics.csv") if (RES / "real_metrics.csv").exists() else pd.DataFrame()
    return sim, real


def summaries(sim, real):
    clean = sim[sim.condition.eq("clean")]
    cols = ["ap", "auroc", "f1", "mcc", "tp", "signed_tp", "sign_accuracy", "signed_ap",
            "signed_recall", "direction_correct", "direction_evaluable", "direction_truth_pairs",
            "direction_both", "direction_neither", "edges", "candidate_edges", "reference_edges",
            "zeros", "seconds"]
    sim.groupby(["dataset", "condition", "protocol", "method"])[cols].agg(
        ["mean", "std", "count"]).to_csv(RES / "simulation_summary.csv")
    records = []
    for label, row in clean.groupby(["dataset", "protocol"]):
        for metric in ["ap", "signed_ap"]:
            for comp in METHODS[1:]:
                output = contrast(row, metric, comp)
                if output:
                    records.append({"dataset": label[0], "protocol": label[1],
                                    "method": comp, "metric": metric, **output})
    add_hsc = clean[(clean.dataset == "HSC") & (clean.protocol == "native") & (clean.replicate >= 4)]
    records.append({"dataset": "HSC extension 4–10", "protocol": "native", "method": "GENIE3+CorrSign",
                    "metric": "signed_ap", **contrast(add_hsc, "signed_ap", "GENIE3+CorrSign")})
    pd.DataFrame(records).to_csv(RES / "paired_comparisons.csv", index=False)
    if not real.empty:
        real.sort_values(["identifier", "protocol", "method"]).to_csv(RES / "real_concordance.csv", index=False)
    f = forest_feedback(clean)
    f.to_csv(RES / "feedback_edges.csv", index=False)
    return f


def forest_feedback(clean):
    records = []
    for dataset in ["dyn-LL", "dyn-CY"]:
        group = clean[(clean.dataset == dataset) & (clean.protocol == "native") &
                      (clean.method == "TEG-Net")]
        for row in group.itertuples():
            raw = RES / "raw" / dataset / row.identifier
            t = pd.read_csv(raw / "truth.csv", index_col=0)
            w = pd.read_csv(raw / "TEG-Net.csv", index_col=0).loc[t.index, t.columns]
            pi = pd.read_csv(raw / "direction_scores.csv", index_col=0).loc[t.index, t.columns]
            predicted = w.to_numpy()
            order = sorted(zip(*np.where((np.abs(predicted) > EPS) & ~np.eye(len(t), dtype=bool))),
                           key=lambda ij: (-abs(predicted[ij]), *ij))
            positions = {ij: i + 1 for i, ij in enumerate(order)}
            offdiag = ~np.eye(len(t), dtype=bool)
            if dataset == "dyn-LL":
                test = t.to_numpy() < 0
            else:
                test = t.to_numpy() != 0
            for i, j in zip(*np.where(test & offdiag)):
                rank = positions.get((i, j), np.inf)
                sign = t.iat[i, j]
                records.append({
                    "dataset": dataset, "replicate": row.replicate, "id": row.identifier,
                    "source": t.columns[j], "target": t.index[i], "true_sign": sign,
                    "pi": pi.iat[i, j], "reverse_pi": pi.iat[j, i], "weight": w.iat[i, j],
                    "reverse_weight": w.iat[j, i], "rank": rank,
                    "skeleton_pair": pi.iat[i, j] + pi.iat[j, i] > 0,
                    "native_signed": rank < np.inf and np.sign(w.iat[i, j]) == sign,
                    "oracle_signed": rank <= row.reference_edges and np.sign(w.iat[i, j]) == sign,
                })
    return pd.DataFrame(records)


def save(figure, name, statistic, units, n, independent, uncertainty):
    FIG.mkdir(exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        figure.savefig(FIG / f"{name}.{ext}", dpi=420 if ext == "png" else None)
    meta = dict(variable=statistic, units=units, n=n, independence_unit=independent,
                uncertainty=uncertainty, final_width_inches=figure.get_figwidth(),
                minimum_font_pt=13, export_formats=["pdf", "svg", "png"])
    (FIG / f"{name}.figure.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    plt.close(figure)


def comparison_dots(values, name, metric, label):
    fig, ax = plt.subplots(figsize=(6.1, 3.45), layout="constrained")
    for position, method in enumerate(reversed(METHODS)):
        value = values.loc[values.method == method, metric].dropna().to_numpy()
        if not len(value):
            continue
        jitter = np.linspace(-0.14, 0.14, len(value))
        ax.scatter(value, position + jitter, marker=GLYPHS[method], color=COLORS[method], alpha=.57, s=28)
        ax.scatter(value.mean(), position, color=COLORS[method], marker=GLYPHS[method],
                   edgecolors="black", linewidth=.8, s=84, zorder=3)
    ax.set(yticks=range(len(METHODS)), yticklabels=list(reversed(METHODS)), xlabel=label, xlim=(0, 1))
    save(fig, name, label, "unitless", int(values.replicate.nunique()), "simulation replicate", "Each replicate and mean")


def workflow():
    fig, ax = plt.subplots(figsize=(6.1, 3.25), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = [
        ("Prepare static expression", "Scale each gene and keep observed zeros"),
        ("Screen candidate pairs", "Choose EBIC Graphical Lasso skeleton"),
        ("Score both directions", "Normalize partial residuals and compare HSIC"),
        ("Estimate a signed network", "Fit STRR, then weight coefficients by direction score"),
    ]
    for i, (topic, detail) in enumerate(labels):
        y = .86 - .24 * i
        box = FancyBboxPatch((.04, y-.086), .92, .172, boxstyle="round,pad=0.008",
                             facecolor="#E8F1F4", edgecolor="#176D82", linewidth=1.0)
        ax.add_patch(box)
        ax.text(.08, y+.025, topic, va="center", weight="bold", color="#183745")
        ax.text(.08, y-.035, detail, va="center", color="#263238")
        if i < 3:
            ax.annotate("", xy=(.5, y-.145), xytext=(.5, y-.09),
                        arrowprops=dict(arrowstyle="-|>", color=TEG, linewidth=1.1))
    save(fig, "Figure1_workflow", "Sequential network inference workflow", "not applicable",
         "not applicable", "not applicable", "Not applicable")


def dropout(sim):
    group = sim[(sim.dataset == "HSC") & (sim.protocol == "native")]
    conds = ["clean", "q50", "q70"]
    for metric, label, methods in [
        ("ap", "Native average precision", METHODS),
        ("signed_recall", "Native signed recall", [m for m in METHODS if m not in {"GENIE3", "GRNBoost2"}]),
    ]:
        fig, ax = plt.subplots(figsize=(6.1, 4.5), layout="constrained")
        for m in methods:
            sub = group[group.method == m].pivot(index="replicate", columns="condition", values=metric).reindex(columns=conds)
            delta = sub.mean()
            ax.plot([0, 1, 2], delta, marker=GLYPHS[m], color=COLORS[m], label=m, linewidth=1.6)
            if m == "TEG-Net":
                for values in sub.to_numpy():
                    ax.plot([0, 1, 2], values, color=TEG, alpha=.17, linewidth=.9)
        ax.set(xticks=[0, 1, 2], xticklabels=conds, xlabel="BEELINE dropout condition", ylabel=label, ylim=(0, 1))
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
        save(fig, "Figure2_dropout_" + metric, label, "unitless", 10, "matched HSC replicate",
             "Means and individual TEG-Net traces")


def case_study():
    data = pd.read_csv(RES / "gata1_pu1_panel.csv")
    fig, ax = plt.subplots(figsize=(6.1, 3.5), layout="constrained")
    ax.scatter(data.Gata1, data.Pu1, s=12, alpha=.18, edgecolors="none", color=TEG, rasterized=True)
    intervals = pd.qcut(data.Gata1, 12, duplicates="drop")
    quant = data.groupby(intervals, observed=True).agg(
        x=("Gata1", "median"), median=("Pu1", "median"),
        lo=("Pu1", lambda s: s.quantile(.1)), hi=("Pu1", lambda s: s.quantile(.9)))
    ax.fill_between(quant.x, quant.lo, quant.hi, alpha=.16, color=TEG)
    ax.plot(quant.x, quant["median"], color="#214758", linewidth=1.7)
    ax.set(xlabel="Gata1 expression, Min–Max scaled", ylabel="Pu1 expression, Min–Max scaled")
    save(fig, "Figure3_Gata1_Pu1", "Binned median and central 80% of Pu1", "scaled expression", len(data),
         "simulated cell in HSC replicate 1", "Empirical 10th–90th quantiles within expression bins")
    file = RES / "raw" / "HSC" / "HSC-2000-1" / "TEG-Net.csv"
    matrix = pd.read_csv(file, index_col=0)
    fig, ax = plt.subplots(figsize=(6.1, 2.55), layout="constrained")
    for i, (source, target) in enumerate([("Pu1", "Gata1"), ("Gata1", "Pu1")]):
        weight = matrix.loc[target, source]
        rank = int(np.sum(np.abs(matrix.to_numpy()) > abs(weight))) + 1
        color = TEG if rank <= 26 else "#61596f"
        ax.barh(i, weight, height=.31, color=color)
        outcome = "retained" if rank <= 26 else "missed"
        ax.text(-.51, i+.22, f"Rank {rank} · Top-26 {outcome}", ha="left", va="bottom", color=color)
    ax.set(xlabel="Native signed edge weight", yticks=[0, 1], yticklabels=["Pu1 → Gata1", "Gata1 → Pu1"],
           xlim=(-.53, .01), ylim=(-.30, 1.61))
    save(fig, "Figure3_reciprocal_edge_calls", "Signed edge weight and Top-26 status", "standardized regression weight",
         1, "simulated HSC replicate", "None")


def cycle_map():
    raw = RES / "raw" / "dyn-LL" / "dyn-LL-2000-2"
    t = pd.read_csv(raw / "truth.csv", index_col=0)
    labels = sorted(t.index, key=lambda gene: int(gene[1:]))
    ref = t.loc[labels, labels].to_numpy()
    weights = pd.read_csv(raw / "TEG-Net.csv", index_col=0).loc[labels, labels].to_numpy()
    possible = ~np.eye(len(t), dtype=bool)
    weights = np.where(possible, weights, 0.0)
    top = np.argsort(-abs(weights.ravel()), kind="stable")[:18]
    call = np.zeros_like(weights, dtype=bool)
    call.ravel()[top] = abs(weights.ravel()[top]) > EPS
    actual = (ref != 0) & possible
    colors = ["#176D82", "#ab5d24", "#61596f"]
    names = ["True positive", "False positive", "False negative"]
    statuses = [call & actual, call & ~actual, ~call & actual]
    fig, ax = plt.subplots(figsize=(6.1, 4.95), layout="constrained")
    for status, color in zip(statuses, colors):
        rows, cols = np.where(status)
        ax.scatter(cols, rows, s=139, color=color, marker="s", alpha=.88)
        for i, j in zip(rows, cols):
            sign = weights[i, j] if call[i, j] else ref[i, j]
            ax.text(j, i, "+" if sign > 0 else "−", color="white", ha="center", va="center", weight="bold")
    ax.scatter([17], [0], s=235, facecolors="none", marker="s", edgecolors="black", linewidths=1.5)
    idx = np.array([0, 3, 6, 9, 12, 15, 17])
    ax.set(xticks=idx, yticks=idx, xticklabels=np.array(labels)[idx], yticklabels=np.array(labels)[idx],
           xlabel="Source gene", ylabel="Target gene", xlim=(-.6, 17.6), ylim=(17.6, -.6), aspect="equal")
    handles = [Patch(facecolor=c, label=n) for c, n in zip(colors, names)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=2, frameon=False)
    legend, lx = plt.subplots(figsize=(6.1, .7), layout="constrained")
    lx.axis("off")
    lx.legend(handles=handles, loc="center", ncol=3, frameon=False)
    save(legend, "legend_cycle_classification", "Directed edge classes", "category", 1,
         "dyn-LL replicate", "None")
    save(fig, "Figure5_dyn_LL_edge_map", "Directed edge class and sign for Top-18", "category", 1,
         "dyn-LL replicate 2", "None. Black outline identifies g18 to g1")


def real_plot(real):
    group = real[real.protocol == "native"]
    fig, ax = plt.subplots(figsize=(6.1, 3.9), layout="constrained")
    names = [name for name in ("mHSC-E", "mHSC-GM", "mHSC-L") if name in set(group.identifier)]
    for idx, name in enumerate(names):
        values = group[group.identifier == name].set_index("method")
        background = (values.reference_edges / values.candidate_edges).iloc[0]
        ax.plot([background, background], [idx-.35, idx+.35], linestyle=":", color="#555555")
        for i, method in enumerate(METHODS):
            if method in values.index:
                ax.scatter(values.loc[method, "ap"], idx + (i - 2.5) * .092, marker=GLYPHS[method],
                           color=COLORS[method], label=method if idx == 0 else None, s=48)
    ax.set(yticks=range(len(names)), yticklabels=names, ylim=(-.55, len(names) - .45),
           xlim=(0, 1), xlabel="Average precision against ChIP-seq reference")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    save(fig, "Figure6_real_mHSC", "Native directed AP against ChIP binding support", "unitless",
         len(names), "BEELINE lineage, descriptive", "None. Dotted ticks show lineage reference prevalence")


def supplemental():
    controls = pd.read_csv(RES / "controls.csv")
    ablation = controls[(controls.group == "ablation") & (controls.protocol == "native")]
    variants = ["full", "neutral direction score", "no conditioning", "no scale normalization", "no STRR selection"]
    fig, ax = plt.subplots(figsize=(6.1, 3.9), layout="constrained")
    for dataset, color, glyph, offset in [("HSC", TEG, "o", -.12), ("dyn-LL", "#B36532", "s", .12)]:
        trials = ablation[ablation.dataset == dataset].pivot(index="replicate", columns="variant", values="signed_ap")
        deltas = trials.subtract(trials["full"], axis=0)
        for i, variant in enumerate(variants):
            vals = deltas[variant].to_numpy()
            ax.scatter(vals, np.full(len(vals), i + offset), color=color, marker=glyph, alpha=.52, s=34)
            ax.scatter(vals.mean(), i + offset, color=color, marker=glyph, edgecolors="black", s=70,
                       label=dataset if i == 0 else None)
    ax.axvline(0, color="#575757", linewidth=.9, linestyle=":")
    ax.set(yticks=range(len(variants)), yticklabels=["Full", "Neutral direction", "No conditioning",
                                                   "No scale normalization", "No STRR selection"],
           xlabel="Signed AP change vs. full method", ylim=(-.45, len(variants) - .50))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    save(fig, "FigureS1_ablation", "Native signed AP difference", "AP units", 3, "replicate per circuit",
         "Three paired differences and their mean in each circuit")
    sens = controls[(controls.group == "sensitivity") & (controls.protocol == "native")]
    for param, label in [("ebic_gamma", "EBIC γ"), ("knn_k", "Variance-neighborhood size"),
                         ("poly_degree", "Polynomial degree")]:
        fig, ax = plt.subplots(figsize=(6.1, 3.4), layout="constrained")
        for dataset, color, glyph in [("HSC", TEG, "o"), ("dyn-LL", "#B36532", "s")]:
            trials = sens[(sens.variable == param) & (sens.dataset == dataset)]
            p = trials.pivot(index="replicate", columns="value", values="signed_ap")
            for row in p.to_numpy():
                ax.plot(p.columns, row, color=color, linewidth=.8, alpha=.22)
            ax.plot(p.columns, p.mean(), color=color, marker=glyph, linewidth=1.75, label=dataset)
        ax.set(xlabel=label, ylabel="Native signed AP", ylim=(0, 1), xticks=list(p.columns))
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
        save(fig, "FigureS2_sensitivity_" + param, "Native signed AP", "unitless", 3,
             "replicate per circuit", "Individual traces and mean by parameter setting")
    times = pd.read_csv(RES / "timing.csv")
    times["total_seconds"] = times.skeleton_and_orientation_seconds + times.reconstruction_seconds
    fig, ax = plt.subplots(figsize=(6.1, 3.4), layout="constrained")
    for ds, color, glyph in [("HSC", TEG, "o"), ("dyn-LL", "#B36532", "s")]:
        group = times[times.dataset == ds].pivot(index="replicate", columns="n", values="total_seconds")
        for row in group.to_numpy():
            ax.plot(group.columns, row, alpha=.25, color=color)
        ax.plot(group.columns, group.median(), color=color, marker=glyph, linewidth=1.75, label=ds)
    ax.set(xlabel="Cells", ylabel="Inference time (s)", xticks=[250, 500, 1000, 2000], yscale="log")
    low, high = ax.get_ylim()
    ticks = [time for time in (0.1, 0.3, 1, 3, 10, 30, 100, 300) if low <= time <= high]
    ax.set_yticks(ticks, labels=[f"{time:g}" for time in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    save(fig, "FigureS3_runtime", "Inference wall time", "seconds", 3, "replicate per circuit",
         "Individual traces and median. Exact-centered HSIC implementation")
    mechanism = pd.read_csv(RES / "mechanism.csv")
    fig, ax = plt.subplots(figsize=(6.1, 2.75), layout="constrained")
    for i, design in enumerate(("single edge", "latent common cause")):
        value = mechanism.loc[mechanism.design == design, "direction_score"].to_numpy()
        y = i + np.linspace(-.15, .15, len(value))
        ax.scatter(value, y, s=24, color=TEG if i == 0 else "#B36532", alpha=.64)
        ax.scatter(np.median(value), i, s=75, color="black", marker="|", linewidth=2)
    ax.axvline(.5, color="#555555", linewidth=1, linestyle=":")
    ax.set(xlim=(0, 1), xlabel="Direction score for X → Y", yticks=[0, 1],
           yticklabels=["True single edge", "Latent common cause"], ylim=(-.5, 1.5))
    save(fig, "FigureS4_location_scale_control", "Relative direction score", "0–1", 40,
         "independent simulation seed per design", "Individual seeds and median")


def main():
    sim, real = table_inputs()
    summaries(sim, real)
    workflow()
    for dataset, number in [("HSC", 2), ("dyn-LL", 4)]:
        selection = sim[(sim.dataset == dataset) & (sim.condition == "clean") & (sim.protocol == "native")]
        comparison_dots(selection, f"Figure{number}_{dataset}_native_AP", "ap", "Native directed average precision")
    dropout(sim)
    case_study()
    cycle_map()
    if not real.empty:
        real_plot(real)
    supplemental()


if __name__ == "__main__":
    main()
