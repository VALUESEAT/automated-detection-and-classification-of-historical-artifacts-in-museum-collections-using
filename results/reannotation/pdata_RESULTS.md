# Pdata re-annotation: before vs after (28 Dec 2026)

> Folder names since 28 Dec 2026: this folder was `Pdata_new/` and is now `Pdata/`. The old labels and weights ("before" here) are in `_archive_old_labels/Pdata_old/`.

**What changed:** I redrew 61 of the 390 Pdata boxes by hand, all of them tighter. Two Night Watch boxes had been on the wrong painting, and I fixed them. One photo (`LastSupper_openverse_122`) moved from validation to training. The test set is the same 37 photos. All three models were then retrained with the same notebook settings (`colab/senior_project_all_models_Pdata_new.ipynb`).

## Fair comparison (`pdata_before_after.png`)
Both the old and the new models are graded against the **corrected** test boxes, and all of them were evaluated the same way on the local PC.

| Model | mAP50 before → after | mAP50-95 before → after | Photo accuracy before → after |
|---|---|---|---|
| YOLO26s | 0.976 → **0.992** | 0.822 → **0.855** (+0.033) | 97.3% → 97.3% |
| RetinaNet | 0.971 → 0.969 | 0.811 → 0.767 (−0.044) | 97.3% → 97.3% |
| SSD300 | 0.959 → **1.000** | 0.789 → 0.727 (−0.062) | 94.6% → **100%** |

Photo accuracy is the share of test photos where the right painting was found with confidence of at least 0.25 (`runs/test_photo_check.csv`). The one YOLO26s and RetinaNet miss is the same photo in both runs: `MonaLisa_commons_320`.

## Scores as the notebook reports them (each run against its own labels)

| Model | Old run, old labels | New run, new labels |
|---|---|---|
| YOLO26s mAP50-95 (test) | 0.873 | 0.846 |
| RetinaNet mAP50-95 (test) | 0.856 | 0.757 |
| SSD300 mAP50-95 (test) | 0.834 | 0.727 |

Don't compare these two columns directly. The old test boxes were looser and easier to overlap, so the old scores look higher than they really are. On the same corrected boxes, the old YOLO26s gets only 0.822.

## Conclusion
- **YOLO26s improved.** It's better on both thresholds: mAP50 0.976 → 0.992 and mAP50-95 0.822 → 0.855. Validation also went up, from 0.900 to 0.936. The new YOLO26s weights are the better model.
- **RetinaNet and SSD300 did not improve at mAP50-95.** SSD300 found every test photo (100%) and reached mAP50 1.000, but its boxes are less tight. Both models were trained only once, so part of the difference may be run-to-run randomness. With 37 test photos, one photo moves the score by about 0.03.

Files: `pdata_before_after.png` (chart), `pdata_before_after.csv` (numbers).
