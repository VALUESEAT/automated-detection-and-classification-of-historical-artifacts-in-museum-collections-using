"""Evidence pack for the defence: test-set confusion matrices (3 collections x 3 models) and test mAP charts.

Output: <project>/reports/model_evidence/
    confusion_matrices/<Collection>_<Model>.png   one per model and collection
    confusion_matrices/<Collection>_all_models.png  the three models side by side
    map_charts/test_mAP50.png, test_mAP50-95.png  grouped bars
    numbers/confusion_<Collection>_<Model>.csv, test_map.csv

Detections come from the same loader as the three-model web app (backup_three_models/server/app.py), so the
matrices show exactly what the app does. Rule: confidence >= 0.25, a prediction counts for a true box when
their overlap (IoU) is >= 0.5, each true box and each prediction used at most once; right-artifact boxes are matched first, then the rest by best overlap.
mAP values are the notebook's test scores (runs/summary.csv), the numbers used in the report.
Run with the web app's Python: webapp/.venv/Scripts/python.exe reports/_build/make_evidence.py
"""
import csv, os, sys
from pathlib import Path

os.environ.setdefault('PROJECT_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.path.join(os.environ['PROJECT_ROOT'], 'webapp', 'backup_three_models', 'server'))
import app as webapp  # noqa: E402  (the backup app's model loader)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'reports' / 'model_evidence'
COLLECTIONS = [('Edata', 'Egyptian artifacts'), ('Tdata', 'Turkish artifacts'), ('Pdata', 'Paintings')]
MODELS = [('yolo', 'YOLO26s'), ('retinanet', 'RetinaNet'), ('ssd', 'SSD300')]
COLOR = {'yolo': '#257de0', 'retinanet': '#f47230', 'ssd': '#00b894'}   # validated categorical slots 1-3
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUES = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
CONF, IOU = 0.25, 0.5
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2})


def pretty(n):
    import re
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', n)
    s = re.sub(r'\b(Of|The|And)\b', lambda m: m.group(0).lower(), s)
    return s[0].upper() + s[1:]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0.0


def confusion(ds, m):
    """Rows: true class + 'background' (extra boxes). Columns: predicted class + 'missed'."""
    names = webapp.class_names(ds); n = len(names)
    cm = np.zeros((n + 1, n + 1), int)
    detect = webapp.get_detector(ds, m)
    d = ROOT / webapp.FOLDER[ds] / 'data' / 'test'
    for f in sorted(os.listdir(d / 'images')):
        img = ImageOps.exif_transpose(Image.open(d / 'images' / f)).convert('RGB'); W, H = img.size
        gts = []
        for line in open(d / 'labels' / f'{os.path.splitext(f)[0]}.txt'):
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = map(float, p[1:5])
                gts.append((int(p[0]), [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]))
        preds = [(list(b), names.index(c), s) for b, c, s in detect(img, CONF)]
        pairs = sorted(((iou(g[1], p[0]), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)), reverse=True)
        used_g, used_p = set(), set()
        # Pass 1: a box of the right artifact claims the true box first (same rule as the photo check), so a
        # second, wrong box on the same object is not allowed to hide a correct detection.
        # Pass 2: whatever is left is matched by overlap alone, which records the wrong-artifact answers.
        for same_class_only in (True, False):
            for v, gi, pi in pairs:
                if v < IOU: break
                if gi in used_g or pi in used_p: continue
                if same_class_only and gts[gi][0] != preds[pi][1]: continue
                used_g.add(gi); used_p.add(pi); cm[gts[gi][0], preds[pi][1]] += 1
        for gi, g in enumerate(gts):
            if gi not in used_g: cm[g[0], n] += 1            # true box nobody found
        for pi, p in enumerate(preds):
            if pi not in used_p: cm[n, p[1]] += 1            # box where there is no artifact
    return names, cm


def draw_cm(ax, names, cm, title):
    n = len(names)
    rows = [pretty(x) for x in names] + ['Background\n(no artifact)']
    cols = [pretty(x) for x in names] + ['Missed\n(not found)']
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    share[n, :] = 0                                           # background row has no total to divide by
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(n + 1):
        for j in range(n + 1):
            v = cm[i, j]
            if (v == 0 and i != j) or (i == n and j == n): continue
            dark = share[i, j] > 0.55
            ax.text(j, i, f'{v}' if i == n else f'{v}\n{share[i, j]:.0%}', ha='center', va='center', fontsize=9,
                    color='#ffffff' if dark else INK, fontweight='bold' if i == j else 'normal')
    ax.set_xticks(range(n + 1), cols, rotation=35, ha='right', fontsize=9)
    ax.set_yticks(range(n + 1), rows, fontsize=9)
    ax.set_xlabel('Predicted by the model'); ax.set_ylabel('True artifact')
    ax.set_xticks(np.arange(-.5, n + 1), minor=True); ax.set_yticks(np.arange(-.5, n + 1), minor=True)
    ax.grid(which='minor', color='#ffffff', linewidth=2); ax.tick_params(which='both', length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.axhline(n - .5, color=INK2, lw=1); ax.axvline(n - .5, color=INK2, lw=1)
    ax.set_title(title, loc='left', fontsize=13, pad=10)


FOOT = ('Test photos only (never seen in training). Confidence >= 0.25; a prediction matches a true box when the overlap '
        '(IoU) >= 0.5.\nCell: number of boxes and share of that true artifact. Diagonal = right artifact.')


def main():
    for sub in ('confusion_matrices', 'map_charts', 'numbers'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    acc_rows = []
    for ds, label in COLLECTIONS:
        results = {}
        for m, mlabel in MODELS:
            names, cm = confusion(ds, m); results[m] = (names, cm)
            n = len(names); right = int(np.trace(cm[:n, :n])); total = int(cm[:n].sum())
            acc_rows.append({'collection': label, 'model': mlabel, 'true boxes': total, 'right artifact': right,
                             'wrong artifact': int(cm[:n, :n].sum() - right), 'missed': int(cm[:n, n].sum()),
                             'extra boxes': int(cm[n, :n].sum())})
            with open(OUT / 'numbers' / f'confusion_{ds}_{mlabel}.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['true \\ predicted'] + names + ['missed'])
                for i, r in enumerate(cm): w.writerow([(names + ['background'])[i]] + r.tolist())
            fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=170)
            draw_cm(ax, names, cm, f'{label}: {mlabel}, test set\n{right} of {total} boxes right')
            fig.text(0.01, 0.01, FOOT, fontsize=7.5, color=INK2)
            fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / 'confusion_matrices' / f'{ds}_{mlabel}.png'); plt.close(fig)
            print(ds, mlabel, f'{right}/{total}', flush=True)
        fig, axs = plt.subplots(1, 3, figsize=(21, 7.2), dpi=150)
        for ax, (m, mlabel) in zip(axs, MODELS):
            names, cm = results[m]; n = len(names)
            draw_cm(ax, names, cm, f'{mlabel} ({int(np.trace(cm[:n, :n]))} of {int(cm[:n].sum())} right)')
        fig.suptitle(f'{label}: test-set confusion matrices', x=0.01, ha='left', fontsize=16)
        fig.text(0.01, 0.01, FOOT.replace('\n', ' '), fontsize=9, color=INK2)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95)); fig.savefig(OUT / 'confusion_matrices' / f'{ds}_all_models.png'); plt.close(fig)

    with open(OUT / 'numbers' / 'confusion_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(acc_rows[0])); w.writeheader(); w.writerows(acc_rows)

    # Test mAP from the notebook's summary.csv
    maps = {}
    for ds, label in COLLECTIONS:
        for r in csv.DictReader(open(ROOT / webapp.FOLDER[ds] / 'runs' / 'summary.csv', encoding='utf-8')):
            if r['split'] == 'test':
                maps[(label, r['model'])] = (float(r['mAP50']), float(r['mAP50-95']))
    with open(OUT / 'numbers' / 'test_map.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['collection', 'model', 'test mAP50', 'test mAP50-95'])
        for (label, mlabel), (a, b) in maps.items(): w.writerow([label, mlabel, round(a, 3), round(b, 3)])

    for k, metric, note in [(0, 'mAP50', 'box overlap of at least 50% counts as found'),
                            (1, 'mAP50-95', 'average over overlaps 50% to 95%: rewards tight boxes')]:
        fig, ax = plt.subplots(figsize=(11, 5.6), dpi=170)
        x = np.arange(len(COLLECTIONS)); w = 0.26
        for i, (m, mlabel) in enumerate(MODELS):
            vals = [maps[(label, mlabel)][k] for _, label in COLLECTIONS]
            bars = ax.bar(x + (i - 1) * (w + 0.01), vals, w, color=COLOR[m], label=mlabel)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=9, color=INK)
        ax.set_xticks(x, [label for _, label in COLLECTIONS], fontsize=11, color=INK)
        ax.set_ylim(0, 1.1); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#bbbbbb')
        ax.set_title(f'Test {metric} by collection and model', loc='left', fontsize=14, pad=26)
        ax.text(0, 1.03, f'{metric}: {note}. Higher is better.', transform=ax.transAxes, fontsize=9.5, color=INK2)
        ax.legend(loc='upper right', bbox_to_anchor=(1, 1.13), ncol=3, frameon=False, fontsize=10)
        fig.text(0.01, 0.01, 'Scores from the Colab notebook (runs/summary.csv), test photos only. '
                 'Turkish and Paintings: re-annotated data (Tdata, Pdata).', fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / 'map_charts' / f'test_{metric}.png'); plt.close(fig)
    print('done ->', OUT)


if __name__ == '__main__':
    main()
