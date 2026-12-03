"""Targeted updates to the manuscript displays and a signed network view."""
from pathlib import Path
from shutil import copyfile
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path as Curve
from PIL import Image, ImageDraw, ImageFont

from figure_layout import FIG, REF, ROOT, COLORS, METHODS, SHORT, SHAPES, SIGNED, figure2, figure4, save


def workflow_labels():
    old = ROOT/'Revision_CBAC-D-26-04814_Reviewer_Points'/'Figures'
    with Image.open(old/'Figure1.png') as src:
        im = src.convert('RGB')
    scale = im.width / 710
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', round(9 * scale))
    for x0, x1, label in [(6, 229, 'F. Network Output Space'),
                          (485, 705, 'D. Macroscopic Network via STRR')]:
        bg = im.getpixel((round((x0 + 2) * scale), round(162 * scale)))
        draw.rectangle(tuple(round(v*scale) for v in (x0, 145, x1, 161)), fill=bg)
        draw.text(((x0 + x1) * scale/2, 153 * scale), label, font=font, fill='#111111', anchor='mm')
    bx0, bx1 = 244, 463
    draw.rectangle(tuple(round(v * scale) for v in (bx0, 7, bx1, 23)),
                   fill=im.getpixel((round(247 * scale), round(13 * scale))))
    bfont = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', round(8.8 * scale))
    draw.text((round((bx0 + bx1) / 2 * scale), round(14.6 * scale)),
              'B. Expression Scaling and Skeleton Perturbation', font=bfont, fill='#111111', anchor='mm')
    im.save(FIG/'Figure1.png', dpi=(600,600))
    im.save(FIG/'Figure1.pdf', resolution=600)
    for ext in ('png', 'pdf'):
        copyfile(old/f'Figure3.{ext}', FIG/f'Figure3.{ext}')


def dropout_panels():
    df = pd.read_csv(REF/'simulated_metrics.csv')
    df = df[(df.dataset == 'HSC') & (df.protocol == 'native')]
    order = ['clean', 'q50', 'q70']
    for metric, methods, name, ylabel in (
        ('ap', METHODS, 'FigureS5A', 'Native directed AP'),
        ('signed_ap', SIGNED, 'FigureS5B', 'Native signed AP'),
    ):
        fig, ax = plt.subplots(figsize=(8,5))
        fig.subplots_adjust(left=.13, right=.98, top=.96, bottom=.29)
        for method in methods:
            table = df[df.method.eq(method)].pivot(index='replicate', columns='condition', values=metric)[order]
            assert table.shape == (10, 3) and table.notna().all().all()
            if method == 'TEG-Net':
                for values in table.to_numpy():
                    ax.plot(range(3), values, lw=.85, color=COLORS[method], alpha=.20)
            ax.plot(range(3), table.mean(), marker=SHAPES[method], color=COLORS[method], lw=2, label=SHORT[method])
        ax.set(xticks=range(3), xticklabels=['Clean','q50','q70'], xlabel='BEELINE dropout condition',
               ylabel=ylabel, ylim=(0,.60), xlim=(-.10,2.10))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#ececec')
        ax.legend(loc='upper center', bbox_to_anchor=(.5,-.25), frameon=False, ncol=3)
        save(fig, name)


def network_figure():
    metrics = pd.read_csv(REF/'simulated_metrics.csv')
    runs = metrics[(metrics.dataset=='dyn-LL') & (metrics.method=='TEG-Net') & (metrics.protocol=='oracle')]
    feedback = pd.read_csv(REF/'feedback_edges.csv')
    recovered = feedback[(feedback.dataset=='dyn-LL') & feedback.oracle_signed].replicate
    selection = runs[runs.replicate.isin(recovered)].copy()
    selection['distance'] = (selection.tp-runs.tp.median()).abs()
    chosen = selection.sort_values(['distance','replicate']).iloc[0]
    assert chosen.replicate == 9
    where = REF/'raw'/'dyn-LL'/str(chosen.identifier)
    truth = pd.read_csv(where/'truth.csv', index_col=0)
    w = pd.read_csv(where/'TEG-Net.csv', index_col=0)
    candidates = [(abs(w.loc[t,s]), i, s, t) for i,(t,s) in enumerate(
        (t,s) for t in w.index for s in w.columns) if t!=s and abs(w.loc[t,s]) > 1e-5]
    ranked = sorted(candidates, key=lambda x: (-x[0], x[1]))[:18]
    actual = {(s,t):int(np.sign(w.loc[t,s])) for _,_,s,t in ranked}
    reference = {(s,t):int(truth.loc[t,s]) for t in truth.index for s in truth.columns if t!=s and truth.loc[t,s]}
    tp = {edge for edge in actual if edge in reference}
    assert len(tp)==chosen.tp and all(actual[e]==reference[e] for e in tp)
    assert ranked[0][2:] == ('g18', 'g1')
    angle = np.pi/2 - np.arange(18)*2*np.pi/18
    xy = {f'g{i}': np.array([np.cos(a), np.sin(a)]) for i,a in enumerate(angle,1)}
    fig, panels = plt.subplots(1,2,figsize=(12.7,6.25))
    fig.subplots_adjust(left=.025,right=.975,bottom=.13,top=.86,wspace=.085)
    ink = {'reference':'#38566b','TP':'#217b77','FP':'#b8784e','FN':'#8a939d','feedback':'#9b4655'}

    def edge(ax, source, target, sign, color, kind):
        start, stop = xy[source], xy[target]
        vector = (stop-start) / np.linalg.norm(stop-start)
        elbow = np.array([-vector[1], vector[0]])
        side = -1 if (int(target[1:])-int(source[1:]))%18 == 1 else 1
        bend = elbow * (.12 * side if kind != 'FP' else -.13)
        middle = .5*(start+stop) + bend
        approach = (stop-middle)/np.linalg.norm(stop-middle)
        start = start + .073*(middle-start)/np.linalg.norm(middle-start)
        stop = stop - .078*approach
        path = Curve([start, middle, stop], [Curve.MOVETO, Curve.CURVE3, Curve.CURVE3])
        alpha, width, linestyle = {'FN':(.88,1.45,'--'), 'FP':(.63,1.20,'-')}.get(kind,(1,2.1,'-'))
        if sign > 0:
            ax.add_patch(FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=12,
                                         color=color, linewidth=width, linestyle=linestyle, alpha=alpha, zorder=2))
        else:
            ax.add_patch(PathPatch(path, fill=False, color=color, linestyle=linestyle,
                                   linewidth=width, alpha=alpha, zorder=2))
            cross = np.array([-approach[1],approach[0]])*.049
            ax.plot(*(np.array([stop-cross,stop+cross]).T), color=color, linewidth=width, alpha=alpha, zorder=2)

    for ind, ax in enumerate(panels):
        ax.set(aspect='equal', xlim=(-1.19,1.19), ylim=(-1.17,1.17)); ax.axis('off')
        ax.set_title(['A   Reference circuit','B   TEG-Net recovery · Top-18'][ind], pad=12, fontsize=17)
        for g,pos in xy.items():
            from matplotlib.patches import Circle
            ax.add_patch(Circle(pos,.074,facecolor='#edf3f6',edgecolor='#8ba1ae',linewidth=.85,zorder=4))
            ax.text(*pos, rf'$g_{{{g[1:]}}}$', ha='center', va='center',fontsize=12,zorder=5)
        for (source,target),sgn in reference.items():
            token = 'reference' if ind==0 else 'TP' if (source,target) in tp else 'FN'
            color = ink['feedback'] if (source,target)==('g18','g1') else ink[token]
            edge(ax,source,target,sgn,color,token)
        if ind==1:
            for (source,target),sgn in actual.items():
                if (source,target) not in reference:
                    edge(ax,source,target,sgn,ink['FP'],'FP')
        if ind==0:
            ax.text(0,.18,'18 reference edges',ha='center',fontsize=14,weight='bold',color=ink['reference'])
            ax.text(0,-.015,'17 activations · 1 inhibition',ha='center',fontsize=11,color='#546573')
    handles = [Line2D([],[],color=ink[k],ls='--' if k=='FN' else '-',lw=2,label=label) for k,label in
               [('TP',f'True positive activation ({sum(actual[e] > 0 for e in tp)})'),('FP',f'False positive ({len(actual)-len(tp)})'),
                ('FN',f'False negative ({len(reference)-len(tp)})'),('feedback','Inhibitory feedback TP (1)')]]
    fig.suptitle('dyn-LL reference and signed recovery',fontsize=21,fontweight='bold',y=.97)
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.054),ncol=4,frameon=False,fontsize=11.5)
    fig.text(.5,.039,'Arrowhead: activation     ·     T-bar: repression',ha='center',va='top',fontsize=10.5,color='#4b5963')
    save(fig,'Figure5')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dropout-only', action='store_true')
    options = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    if not options.dropout_only:
        if (ROOT/'Revision_CBAC-D-26-04814_Reviewer_Points'/'Figures').exists():
            workflow_labels()
        figure2()
        figure4()
        network_figure()
    dropout_panels()
