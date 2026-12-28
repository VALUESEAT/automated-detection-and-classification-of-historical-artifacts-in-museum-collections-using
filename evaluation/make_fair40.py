"""Edata equal-training comparison (40-epoch notebook): confusion matrices and test mAP charts.

Output: <project>/reports/40 fair outputs/
    confusion_matrices/  Edata_<Model>_40ep.png (one per model) and Edata_all_models_40ep.png
    map_charts/          test_mAP50.png, test_mAP50-95.png (first run vs equal 40-epoch run), fair40_numbers.csv
Weights: Edata/runs/<model>/weights/best.pt (first run) and Edata/runs_e40/<model>/weights/best.pt (40-epoch run).
All scores are computed here on the Edata test set, the same way for every model.
The number of epochs each 40-epoch model really ran is read from its results.csv and shown when it is below 40.
Run: webapp/.venv/Scripts/python.exe reports/_build/make_fair40.py
"""
import csv, importlib.util, os, sys

spec = importlib.util.spec_from_file_location('ev', __import__('os').path.join(__import__('os').path.dirname(__file__), 'make_evidence.py'))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

import matplotlib.pyplot as plt  # noqa: E402  (backend set by make_evidence)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchmetrics.detection import MeanAveragePrecision  # noqa: E402
from torchvision.transforms.functional import to_tensor  # noqa: E402
from ultralytics import YOLO  # noqa: E402

W = ev.webapp
ROOT = ev.ROOT
OUT = ROOT / 'reports' / '40 fair outputs'
EDATA = ROOT / 'Edata'
TEST = EDATA / 'data' / 'test'
NAMES = W.class_names('Edata')
RUNS = [('first', 'runs', 'First run (own settings)'), ('e40', 'runs_e40', 'Equal training (40 epochs, flips only)')]


def epochs_run(runs, folder):
    p = EDATA / runs / folder / 'results.csv'
    return sum(1 for _ in open(p)) - 1 if p.exists() else None


def use_runs(runs):
    W._cache.clear()
    W.weights_path = lambda ds, m: ROOT / ds / runs / W.MODELS[m] / 'weights' / 'best.pt'


def map_scores(m):
    if m == 'yolo':
        r = YOLO(str(W.weights_path('Edata', 'yolo'))).val(
            data=str(EDATA / 'data' / 'data.yaml'), split='test', imgsz=640, batch=8, workers=0, verbose=False,
            plots=False, project=str(OUT / '_tmp'), name='v', exist_ok=True)
        return r.box.map50, r.box.map
    model = W.build_tv(m, len(NAMES))
    model.load_state_dict(torch.load(W.weights_path('Edata', m), map_location='cpu')); model.to('cuda').eval()
    met = MeanAveragePrecision(box_format='xyxy', iou_type='bbox')
    with torch.no_grad():
        for f in sorted(os.listdir(TEST / 'images')):
            im = Image.open(TEST / 'images' / f).convert('RGB'); w, h = im.size; b, l = [], []
            for line in open(TEST / 'labels' / f'{os.path.splitext(f)[0]}.txt'):
                p = line.split(); cx, cy, bw, bh = map(float, p[1:5])
                b.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]); l.append(int(p[0]) + 1)
            o = model([to_tensor(im).to('cuda')])[0]
            met.update([{k: o[k].cpu() for k in ('boxes', 'scores', 'labels')}],
                       [{'boxes': torch.tensor(b).reshape(-1, 4), 'labels': torch.tensor(l)}])
    r = met.compute(); del model; torch.cuda.empty_cache()
    return r['map_50'].item(), r['map'].item()


def main():
    for sub in ('confusion_matrices', 'map_charts'):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rows, cms = [], {}
    for key, runs, label in RUNS:
        use_runs(runs)
        for m, ml in ev.MODELS:
            m50, m5095 = map_scores(m)
            names, cm = ev.confusion('Edata', m); n = len(names)
            ep = epochs_run(runs, W.MODELS[m])
            rows.append({'run': label, 'model': ml, 'epochs run': ep, 'test mAP50': round(m50, 3), 'test mAP50-95': round(m5095, 3),
                         'boxes right': int(np.trace(cm[:n, :n])), 'wrong artifact': int(cm[:n, :n].sum() - np.trace(cm[:n, :n])),
                         'missed': int(cm[:n, n].sum()), 'extra boxes': int(cm[n, :n].sum()), 'true boxes': int(cm[:n].sum())})
            if key == 'e40':
                cms[m] = (names, cm, ep)
            print(rows[-1], flush=True)

    def ep_note(ep):
        return '' if ep is None or ep >= 40 else f' ({ep} of 40 epochs)'

    # confusion matrices of the 40-epoch run
    for m, ml in ev.MODELS:
        names, cm, ep = cms[m]; n = len(names); right = int(np.trace(cm[:n, :n]))
        fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=170)
        ev.draw_cm(ax, names, cm, f'Egyptian artifacts: {ml}{ep_note(ep)}\nequal training, {right} of {int(cm[:n].sum())} boxes right')
        fig.text(0.01, 0.01, ev.FOOT, fontsize=7.5, color=ev.INK2)
        fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / 'confusion_matrices' / f'Edata_{ml}_40ep.png'); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(21, 7.4), dpi=150)
    for ax, (m, ml) in zip(axs, ev.MODELS):
        names, cm, ep = cms[m]; n = len(names)
        ev.draw_cm(ax, names, cm, f'{ml}{ep_note(ep)}: {int(np.trace(cm[:n, :n]))} of {int(cm[:n].sum())} right')
    fig.suptitle('Egyptian artifacts, equal training (40 epochs, flips only): test-set confusion matrices', x=0.01, ha='left', fontsize=16)
    fig.text(0.01, 0.01, ev.FOOT.replace('\n', ' '), fontsize=9, color=ev.INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95)); fig.savefig(OUT / 'confusion_matrices' / 'Edata_all_models_40ep.png'); plt.close(fig)

    # test mAP charts: first run vs equal training, per model
    with open(OUT / 'map_charts' / 'fair40_numbers.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    get = {(r['run'], r['model']): r for r in rows}
    for metric, col, note in [('mAP50', 'test mAP50', 'a box overlap of at least 50% counts as found'),
                              ('mAP50-95', 'test mAP50-95', 'average over overlaps 50% to 95%: rewards tight boxes')]:
        fig, ax = plt.subplots(figsize=(11, 5.8), dpi=170)
        x = np.arange(len(ev.MODELS)); wd = 0.36
        first = [get[(RUNS[0][2], ml)][col] for _, ml in ev.MODELS]
        fair = [get[(RUNS[1][2], ml)][col] for _, ml in ev.MODELS]
        ax.bar(x - wd / 2 - 0.01, first, wd, color='#c4c4c4')
        ax.bar(x + wd / 2 + 0.01, fair, wd, color=[ev.COLOR[m] for m, _ in ev.MODELS])
        for xi, a, b in zip(x, first, fair):
            ax.text(xi - wd / 2 - 0.01, a + 0.01, f'{a:.3f}', ha='center', va='bottom', fontsize=9, color=ev.INK)
            ax.text(xi + wd / 2 + 0.01, b + 0.01, f'{b:.3f}', ha='center', va='bottom', fontsize=9, color=ev.INK, fontweight='bold')
        labels = [f'{ml}{ep_note(cms[m][2])}' for m, ml in ev.MODELS]
        ax.set_xticks(x, labels, fontsize=11, color=ev.INK)
        ax.set_ylim(0, 1.1); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.grid(True, color=ev.GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#bbbbbb')
        ax.set_title(f'Egyptian artifacts: test {metric}, first run vs equal training', loc='left', fontsize=14, pad=26)
        ax.text(0, 1.03, f'{metric}: {note}. Grey: first run. Colour: equal training (40 epochs, horizontal flips only).',
                transform=ax.transAxes, fontsize=9.5, color=ev.INK2)
        fig.text(0.01, 0.01, 'Edata test set (264 photos), all scores computed the same way on the local PC. First run: YOLO26s up to '
                 '100 epochs with Ultralytics augmentation; RetinaNet and SSD300 15 epochs.', fontsize=8, color=ev.INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / 'map_charts' / f'test_{metric}.png'); plt.close(fig)
    import shutil; shutil.rmtree(OUT / '_tmp', ignore_errors=True)
    print('done ->', OUT)


if __name__ == '__main__':
    main()
