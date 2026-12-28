"""Report figures in the same style as the first report charts (serif font, blue/orange/green).

Makes, in reports/_build/figs/:
    fig5_1_map.png             test mAP@0.5:0.95 and mAP@0.5 per collection (Figure 5.1)
    fig5_2_per_class.png       test mAP@0.5:0.95 per class, one panel per collection (Figure 5.2)
    fig5_6_photos.png          share of test photos with every artifact found (Figure 5.6)
    fig5_7_reannotation.png    before/after the re-annotation, graded on the corrected test boxes (new Figure 5.7)
Sources: <Dataset>/runs/summary.csv, <Dataset>/runs/test_photo_check.csv, <Dataset>/comparison/*_before_after.csv
Run: webapp/.venv/Scripts/python.exe reports/_build/make_report_figs.py
"""
import csv, os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'reports' / '_build' / 'figs'
SETS = [('Edata', 'Egyptian (Edata)'), ('Tdata', 'Turkish (Tdata)'), ('Pdata', 'Paintings (Pdata)')]
MODELS = ['YOLO26s', 'RetinaNet', 'SSD300']
COL = {'YOLO26s': '#2b70db', 'RetinaNet': '#e8743b', 'SSD300': '#1aa878'}
CLASS_ORDER = {
    'Edata': [('Golden Mask of Tutankhamun', 'Golden Mask'), ('Mummy of Ramses II', 'Mummy of\nRamses II'),
              ('Narmer Palette', 'Narmer\nPalette'), ('Sphinx', 'Sphinx'), ('The Solar Boat of Khufu', 'Solar Boat\nof Khufu')],
    'Tdata': [('IshtarGatePanel', 'Ishtar Gate\npanel'), ('DeesisMosaic', 'Deesis\nmosaic'), ('ZoeMosaic', 'Empress Zoe\nmosaic'),
              ('ObeliskOfTheodosius', 'Obelisk of\nTheodosius'), ('MedusaHead', 'Medusa\nhead')],
    'Pdata': [('MonaLisa', 'Mona Lisa'), ('StarryNight', 'The Starry\nNight'), ('NightWatch', 'The Night\nWatch'),
              ('LastSupper', 'The Last\nSupper'), ('BirthOfVenus', 'The Birth\nof Venus')],
}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False})


def test_rows(ds):
    return {r['model']: r for r in csv.DictReader(open(ROOT / ds / 'runs' / 'summary.csv', encoding='utf-8')) if r['split'] == 'test'}


def grid(ax):
    ax.yaxis.grid(True, color='#d9d9d9'); ax.set_axisbelow(True)


def bars(ax, groups, values, ymin, ymax, fmt, labels, w=0.26):
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        v = values[m]
        ax.bar(x + (i - 1) * w, v, w, color=COL[m], label=m)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * w, vi + (ymax - ymin) * 0.012, fmt.format(vi), ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x, labels if labels else groups); ax.set_ylim(ymin, ymax); grid(ax)


def fig_5_1():
    data = {ds: test_rows(ds) for ds, _ in SETS}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for ax, key, ttl, ymin, ymax in [(axs[0], 'mAP50-95', 'Test mAP@0.5:0.95', 0, 1.0), (axs[1], 'mAP50', 'Test mAP@0.5', 0.8, 1.02)]:
        vals = {m: [float(data[ds][m][key]) for ds, _ in SETS] for m in MODELS}
        bars(ax, [l for _, l in SETS], vals, ymin, ymax, '{:.3f}', None)
        ax.set_title(ttl); ax.set_ylabel(ttl.replace('Test ', ''))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / 'fig5_1_map.png'); plt.close(fig)


def fig_5_2():
    fig, axs = plt.subplots(3, 1, figsize=(12, 13.5), dpi=150)
    for ax, (ds, _) in zip(axs, SETS):
        rows = test_rows(ds)
        vals = {m: [float(rows[m][c]) for c, _ in CLASS_ORDER[ds]] for m in MODELS}
        bars(ax, [c for c, _ in CLASS_ORDER[ds]], vals, 0, 1.05, '{:.3f}', [l for _, l in CLASS_ORDER[ds]])
        ax.set_title(f'{ds}: test mAP@0.5:0.95 per class'); ax.set_ylabel('mAP@0.5:0.95')
    axs[0].legend(loc='upper right', ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'fig5_2_per_class.png'); plt.close(fig)


def fig_5_6():
    key = {'YOLO26s': 'yolo', 'RetinaNet': 'retinanet', 'SSD300': 'ssd'}
    vals = {m: [] for m in MODELS}
    for ds, _ in SETS:
        rows = list(csv.DictReader(open(ROOT / ds / 'runs' / 'test_photo_check.csv', encoding='utf-8')))
        for m in MODELS:
            vals[m].append(100 * sum(r[key[m]] == 'correct' for r in rows) / len(rows))
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
    bars(ax, [l for _, l in SETS], vals, 80, 101.5, '{:.1f}%', None)
    ax.set_title('Test photos with every artifact found'); ax.set_ylabel('Test photos correct (%)')
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / 'fig5_6_photos.png'); plt.close(fig)


def fig_5_7():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for ax, ds, ttl in [(axs[0], 'Tdata', 'Turkish (Tdata)'), (axs[1], 'Pdata', 'Paintings (Pdata)')]:
        rows = {r['model']: r for r in csv.DictReader(open(ROOT / ds / 'comparison' / f'{ds.lower()}_before_after.csv', encoding='utf-8'))}
        x = np.arange(len(MODELS)); w = 0.36
        before = [float(rows[m]['mAP50-95_before']) for m in MODELS]
        after = [float(rows[m]['mAP50-95_after']) for m in MODELS]
        ax.bar(x - w / 2, before, w, color='#bfbfbf', label='Before (old labels)')
        ax.bar(x + w / 2, after, w, color=[COL[m] for m in MODELS], label='After (re-annotated)')
        for xi, b, a in zip(x, before, after):
            ax.text(xi - w / 2, b + 0.012, f'{b:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(xi + w / 2, a + 0.012, f'{a:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_xticks(x, MODELS); ax.set_ylim(0, 1.0); grid(ax)
        ax.set_title(f'{ttl}: test mAP@0.5:0.95 before and after'); ax.set_ylabel('mAP@0.5:0.95')
    from matplotlib.patches import Patch
    fig.legend([Patch(color='#bfbfbf'), Patch(color='#2b70db')], ['Before: model trained on the old labels',
               'After: model trained on the re-annotated labels (colour = model)'], loc='lower center', ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT / 'fig5_7_reannotation.png'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fig_5_1(); fig_5_2(); fig_5_6(); fig_5_7()
    print('saved to', OUT)
