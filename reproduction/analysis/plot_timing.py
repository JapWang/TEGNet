"""Render the nested serial timing measurements in Supplementary Fig. S3."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import pandas as pd


def timing_plot(csv, folder):
    data = pd.read_csv(csv)
    data['total_seconds'] = data.skeleton_and_orientation_seconds + data.reconstruction_seconds
    assert data.groupby('dataset').size().to_dict() == {'HSC':12, 'dyn-LL':12}
    sizes = [250, 500, 1000, 2000]
    plt.rcParams.update({'font.family':'Arial','font.size':13,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig, ax = plt.subplots(figsize=(6.1, 3.4), layout='constrained')
    for name, color, marker in [('HSC','#216779','o'), ('dyn-LL','#B36532','s')]:
        p = data[data.dataset == name].pivot(index='replicate', columns='n', values='total_seconds')[sizes]
        assert list(p.index) == [1,2,3] and p.notna().all().all() and (p > 0).all().all()
        for traced in p.to_numpy():
            ax.plot(sizes, traced, color=color, alpha=.25, linewidth=1.2)
        ax.plot(sizes, p.median(), color=color, marker=marker, linewidth=1.9, label=name)
    ax.set(xlabel='Cells', ylabel='Inference time (s)', xticks=sizes, yscale='log')
    low, high = ax.get_ylim()
    ticks = [x for x in (1,3,10,30,100,300) if low <= x <= high]
    ax.set_yticks(ticks, labels=[str(v) for v in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
    for ext in ('png','pdf','svg'):
        fig.savefig(folder/f'FigureS3_runtime.{ext}', dpi=500, bbox_inches='tight', pad_inches=.06, facecolor='white')
    plt.close(fig)
    return data


if __name__ == '__main__':
    base = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument('--timing', type=Path, default=base/'results'/'timing.csv')
    p.add_argument('--figures', type=Path, default=base/'Figures')
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    timing_plot(args.timing, args.figures)
