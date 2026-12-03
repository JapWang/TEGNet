"""Restore the submitted panel layouts using the audited revision scores."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REV = Path(__file__).resolve().parents[1]
ROOT = REV.parent
REF = ROOT / "Revision_CBAC-D-26-04814" / "results"
if not REF.exists():
    REF = REV / "results"
FIG = REV / "Figures"
ORIGINAL = ROOT / "Computational Biology and Chemistry" / "Figures"
METHODS = ["TEG-Net", "GENIE3", "GRNBoost2", "GENIE3+CorrSign", "DirectLiNGAM", "NOTEARS"]
SIGNED = ["TEG-Net", "GENIE3+CorrSign", "DirectLiNGAM", "NOTEARS"]
COLORS = dict(zip(METHODS, ["#dc6859", "#68b0cb", "#54a895", "#8191b6", "#dc9985", "#a79a80"]))
SHAPES = dict(zip(METHODS, ["D", "o", "s", "^", "v", "P"]))
SHORT = dict(zip(METHODS, ["TEG-Net", "GENIE3", "GRNBoost2", "GENIE3+Sign", "LiNGAM", "NOTEARS"]))
WRAPPED = SHORT | {"GENIE3+CorrSign": "GENIE3\n+Sign", "GRNBoost2": "GRN\nBoost2"}
DATA = pd.read_csv(REF / "simulated_metrics.csv")
plt.rcParams.update({"font.family": "Arial", "font.size": 14, "axes.labelsize": 15,
                     "axes.titlesize": 16, "axes.titleweight": "bold",
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def mean_std(frame, methods, name):
    return tuple(frame.groupby("method")[name].agg(["mean", "std"]).reindex(methods).to_numpy().T)


def select(dataset, condition="clean", first=None):
    frame = DATA[(DATA.dataset == dataset) & (DATA.condition == condition) & (DATA.protocol == "oracle")]
    return frame if first is None else frame[frame.replicate <= first]


def panel(ax, label, title):
    ax.set_title(title, loc="center", pad=10)
    ax.text(-.13, 1.065, label, transform=ax.transAxes, fontsize=18, weight="bold", clip_on=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e9e9e9", linewidth=.55)


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=350 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=.14, facecolor="white")
    plt.close(fig)


def figure2():
    frame = select("HSC", first=3)
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.14))
    a, b, d = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    csub = grid[1, 0].subgridspec(2, 1, hspace=.09)
    c = fig.add_subplot(csub[0])
    cs = fig.add_subplot(csub[1], sharex=c)
    fig.suptitle("TEG-Net: Topology and regulatory sign inference on the HSC micro-circuit",
                 fontsize=20, fontweight="bold")
    panel(a, "A", "Topological accuracy (Top-26)")
    x = np.arange(len(METHODS))
    for key, offset, name, alpha, hatch in [("auroc", -.17, "AUROC", .90, None), ("ap", .17, "AP", .53, "//")]:
        centers, errors = mean_std(frame, METHODS, key)
        a.bar(x+offset, centers, yerr=errors, capsize=3.5, width=.30, color=[COLORS[m] for m in METHODS],
              alpha=alpha, linewidth=.55, edgecolor="#3b3b3b", hatch=hatch, label=name)
        a.text(offset, centers[0]+errors[0]+.028, f"{centers[0]:.3f}", horizontalalignment="center",
               fontsize=12, fontweight="bold")
    a.set(ylabel="Score", xticks=x, xticklabels=[WRAPPED[m] for m in METHODS], ylim=(0, .92))
    a.legend(loc="upper right", frameon=False, ncol=2)
    panel(b, "B", "Regulatory sign recovery (Top-26)")
    x = np.arange(len(SIGNED))
    for key, offset, name, alpha in [
        ("sign_accuracy", -.17, "Sign accuracy", .90), ("signed_tp", .17, "Signed TP / K", .50)]:
        centers, errors = mean_std(frame, SIGNED, key)
        if key == "signed_tp":
            centers, errors = centers/26, errors/26
        b.bar(x+offset, centers, yerr=errors, capsize=3.5, width=.30, color=[COLORS[m] for m in SIGNED],
              alpha=alpha, linewidth=.55, edgecolor="#3b3b3b", label=name)
    b.set(xticks=x, xticklabels=[SHORT[m] for m in SIGNED], ylabel="Score or fraction of K", ylim=(0, 1.23))
    b.legend(loc="upper right", frameon=False, ncol=2)
    panel(c, "C", "Dropout response (10 matched HSC replicates)")
    keys = ["clean", "q50", "q70"]
    sample = DATA[(DATA.dataset == "HSC") & (DATA.protocol == "oracle")]
    for axis, metric in [(c, 'ap'), (cs, 'sign_accuracy')]:
        traces = sample[sample.method.eq('TEG-Net')].pivot(index='replicate', columns='condition', values=metric)
        for row in traces[keys].to_numpy():
            axis.plot(range(3), row, lw=.85, color=COLORS['TEG-Net'], alpha=.19, zorder=1)
    for method in ["TEG-Net", "GENIE3", "GRNBoost2"]:
        y = sample[sample.method.eq(method)].groupby("condition").ap.mean().reindex(keys)
        c.plot(range(3), y, marker=SHAPES[method], linewidth=2, color=COLORS[method],
               linestyle="-" if method == "TEG-Net" else "--", label=SHORT[method])
    c.set(ylabel="AP", ylim=(.20,.56))
    c.tick_params(labelbottom=False)
    c.legend(loc="lower left", frameon=False, ncol=3)
    for method in ["TEG-Net", "GENIE3+CorrSign"]:
        y = sample[sample.method.eq(method)].groupby("condition").sign_accuracy.mean().reindex(keys)
        cs.plot(range(3), y, marker=SHAPES[method], linewidth=2, color=COLORS[method],
                linestyle="-" if method == "TEG-Net" else "--", label=SHORT[method])
    cs.set(xticks=range(3), xticklabels=["Clean", "q50", "q70"], xlabel="BEELINE dropout condition",
           ylabel="Sign accuracy", ylim=(.54,1.02))
    cs.grid(axis="y", color="#e9e9e9", linewidth=.55)
    cs.legend(loc="lower left", frameon=False)
    panel(d, "D", "Topology and sign recovery")
    align = {"TEG-Net": (-9, 13), "GENIE3+CorrSign": (7,-13), "DirectLiNGAM": (-10,-18), "NOTEARS": (6,9)}
    for method in SIGNED:
        group = frame[frame.method.eq(method)]
        px, py = group.ap.mean(), group.sign_accuracy.mean()
        d.scatter(group.ap, group.sign_accuracy, color=COLORS[method], marker=SHAPES[method], s=32, alpha=.25)
        d.errorbar(px, py, xerr=group.ap.std(), yerr=group.sign_accuracy.std(), marker=SHAPES[method],
                   color=COLORS[method], mec="#343434", capsize=3.5, ms=9)
        d.annotate(SHORT[method], (px,py), xytext=align[method], textcoords="offset points", fontsize=12,
                   ha="right" if method in {"TEG-Net", "DirectLiNGAM"} else "left")
    d.set(xlabel="AP (Top-26)", ylabel="Sign accuracy (Top-26)", xlim=(.216,.488), ylim=(.65,1.075))
    save(fig, "Figure2")


def envelope(ax, x, y, color):
    x, y = np.array(x), np.array(y)
    ax.scatter(x, y, s=11, alpha=.11, color=color, rasterized=True)
    data = pd.DataFrame({"x": x, "y": y})
    data["bin"] = pd.qcut(data.x, 16, duplicates="drop")
    rows = data.groupby("bin", observed=True).agg(x=("x","median"), y=("y","median"),
            lo=("y",lambda z:z.quantile(.1)), hi=("y",lambda z:z.quantile(.9)))
    ax.fill_between(rows.x, rows.lo, rows.hi, color=color, alpha=.14)
    ax.plot(rows.x, rows.y, color=color, linewidth=2)


def figure3():
    data = pd.read_csv(REF / "gata1_pu1_panel.csv")
    hsic = pd.read_csv(REF / "raw/HSC/HSC-2000-1/hsic_source_target.csv", index_col=0)
    f, r = hsic.loc["Gata1","Pu1"], hsic.loc["Pu1","Gata1"]
    fig, axs = plt.subplots(2,2,figsize=(13.6,8.1),layout="constrained")
    a,b,c,d = axs.flat
    fig.suptitle("White-box analysis of the reciprocal Gata1–Pu1 pair", fontsize=20, fontweight="bold")
    panel(a,"A","Scaled expression")
    envelope(a,data.Gata1,data.Pu1,"#b74949")
    a.set(xlabel="Gata1 expression", ylabel="Pu1 expression")
    panel(b,"B","Gata1 → Pu1")
    envelope(b,data.Gata1_partial,data.Pu1_residual_given_Gata1,"#497e9d")
    b.set(xlabel="Gata1 partial residual",ylabel="Pu1 normalized residual")
    b.text(.96,.92,f"HSIC = {f:.4f}",transform=b.transAxes,ha="right",weight="bold")
    panel(c,"C","Pu1 → Gata1")
    envelope(c,data.Pu1_partial,data.Gata1_residual_given_Pu1,"#a55051")
    c.set(xlabel="Pu1 partial residual",ylabel="Gata1 normalized residual")
    c.text(.96,.92,f"HSIC = {r:.4f}",transform=c.transAxes,ha="right",weight="bold")
    panel(d,"D","Directional asymmetry and signed calls")
    d.bar([0,1],[f,r], width=.54,color=["#70b7da","#647181"])
    d.set(xticks=[0,1],xticklabels=["Gata1 → Pu1","Pu1 → Gata1"],ylabel="HSIC",ylim=(0,.0126))
    for x,h,s in [(0,f,"Rank 1 · retained"),(1,r,"Rank 58 · missed")]:
        d.text(x,h+.0003,s,ha="center",fontsize=13)
    d.text(.05,.94,"Both reference edges are repressive",transform=d.transAxes,fontsize=13,va="top",
           bbox={"facecolor":"#fff4e1","edgecolor":"#d69a57","pad":5})
    save(fig,"Figure3")


def figure4():
    frame = select("dyn-LL")
    fig, axs = plt.subplots(2,2,figsize=(14,9.25),layout="constrained")
    a,b,c,d = axs.flat
    fig.suptitle("TEG-Net on dyn-LL: Multi-metric benchmark (10 replicates)",fontsize=20,fontweight="bold")
    panel(a,"A","Topology summary on the original scales")
    y = np.arange(len(METHODS))
    for key,offset,kind,alpha in [("auroc",-.16,"AUROC",.9),("ap",.16,"AP",.52)]:
        centers,errors=mean_std(frame,METHODS,key)
        a.barh(y+offset,centers,xerr=errors, height=.26,capsize=3,
               color=[COLORS[m] for m in METHODS],alpha=alpha,
               hatch='///' if key=='ap' else None, edgecolor='#4d5357', linewidth=.5)
    a.set(yticks=y,yticklabels=[SHORT[m] for m in METHODS],xlim=(0,1),xlabel="Score (Top-18)")
    a.invert_yaxis()
    a.legend(handles=[Patch(facecolor='#62676b', edgecolor='#42474a', label='AUROC'),
                      Patch(facecolor='#ededed', edgecolor='#42474a', hatch='///', label='AP')],
             loc="lower right",frameon=False)
    panel(b,"B","AP distribution (10 replicates)")
    order=["TEG-Net","GRNBoost2","NOTEARS","GENIE3+CorrSign","GENIE3","DirectLiNGAM"]
    for i,method in enumerate(order):
        ap=frame[frame.method.eq(method)].ap.to_numpy()
        v=b.violinplot(ap,positions=[i-.13],widths=.55,side="low",showextrema=False)
        v["bodies"][0].set_facecolor(COLORS[method])
        b.boxplot(ap,positions=[i],widths=.15,showfliers=False,
                  medianprops={"color":"#343434"},boxprops={"color":COLORS[method]})
        b.scatter(i+np.linspace(.1,.24,len(ap)),ap,s=24,color=COLORS[method],alpha=.61)
    b.set(xticks=np.arange(6),xticklabels=[WRAPPED[m] for m in order],ylabel="AP (Top-18)",ylim=(0,.51))
    panel(c,"C","Matthews correlation coefficient")
    order2=["TEG-Net","GRNBoost2","NOTEARS","GENIE3","GENIE3+CorrSign","DirectLiNGAM"]
    for i,method in enumerate(order2):
        scores=frame[frame.method.eq(method)].mcc.to_numpy()
        c.hlines(i,0,scores.mean(),color=COLORS[method],alpha=.5)
        c.scatter(scores,i+np.linspace(-.1,.1,len(scores)),s=20,color=COLORS[method],alpha=.5)
        c.errorbar(scores.mean(),i,xerr=scores.std(ddof=1),color=COLORS[method],ms=9,
                   marker=SHAPES[method],mec="#363636",capsize=4)
    c.set(yticks=np.arange(6),yticklabels=[SHORT[m] for m in order2],xlabel="MCC (Top-18)",xlim=(-.05,.66))
    c.invert_yaxis()
    panel(d,"D","Topology and signed-edge yield")
    for method in SIGNED:
        group=frame[frame.method.eq(method)]
        d.scatter(group.ap,group.signed_tp,color=COLORS[method],marker=SHAPES[method],s=32,alpha=.26)
        d.errorbar(group.ap.mean(),group.signed_tp.mean(),xerr=group.ap.std(),yerr=group.signed_tp.std(),
                   color=COLORS[method],marker=SHAPES[method],mec="#343434",capsize=4,ms=9,label=SHORT[method])
    d.set(xlabel="AP (Top-18)",ylabel="Signed TP count (Top-18)",xlim=(.025,.46),ylim=(0,13))
    d.legend(loc="lower right",frameon=False,ncol=2)
    save(fig,"Figure4")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    shutil.copyfile(ORIGINAL / "Figure1.pdf", FIG / "Figure1.pdf")
    figure2()
    figure3()
    figure4()
