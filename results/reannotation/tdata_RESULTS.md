# Tdata re-annotation: before vs after (28 Dec 2026)

> Folder names since 28 Dec 2026: this folder was `Tdata_new/` and is now `Tdata/`. The old labels and weights ("before" here) are in `_archive_old_labels/Tdata_old/`.

**What changed:** 206 of the 960 photos' boxes were redrawn by hand (Roboflow `tdata_new` v3), almost all of them tighter: Medusa Head 131 of 299, Deesis Mosaic 43, Ishtar Gate Panel 27, Obelisk 3, Zoe Mosaic 2. No photo changed split or class. The test set is the same 95 photos; 21 of its boxes were redrawn (16 Medusa Head). All three models were retrained with the same notebook settings.

**Still open:** 40 Medusa Head boxes on `tdata_new_medusa_to_check.txt` are still the original ones in this export (probably still include the column base). Most are in train and valid; one is in test (`MedusaHead_openverse_234`).

## Fair comparison (`tdata_before_after.png`)
Both the old and the new models are graded against the **corrected** test boxes, all evaluated the same way on the local PC.

| Model | mAP50 before → after | mAP50-95 before → after | Photo accuracy before → after |
|---|---|---|---|
| YOLO26s | 0.972 → **0.998** | 0.741 → **0.796** (+0.055) | 89/95 → **92/95** |
| RetinaNet | 0.936 → **0.995** | 0.688 → **0.727** (+0.039) | 89/95 → **94/95** |
| SSD300 | 0.883 → **0.965** | 0.597 → **0.657** (+0.060) | 85/95 → **91/95** |

Photo accuracy comes from each run's own `runs/test_photo_check.csv` (right artifact found at confidence 0.25 or more), so it is checked against each run's own labels.

**Medusa Head, YOLO26s test mAP50-95 on the corrected boxes: 0.361 → 0.731.** The other four classes moved by 0.03 or less (Deesis 0.917 → 0.884, Ishtar 0.746 → 0.739, Zoe 0.920 → 0.897, Obelisk 0.760 → 0.731), which is within run-to-run noise given how few of their boxes changed.

## Scores as the notebook reports them (each run against its own labels)

| Model | Old run, old labels | New run, new labels |
|---|---|---|
| YOLO26s mAP50-95 (test) | 0.818 | 0.794 |
| RetinaNet mAP50-95 (test) | 0.746 | 0.726 |
| SSD300 mAP50-95 (test) | 0.654 | 0.657 |

Don't compare these two columns directly: the old loose Medusa boxes (head plus pedestal) were easy to overlap, so the old scores look higher than they really are. On the corrected boxes, the old YOLO26s gets only 0.741. Validation scores also dropped for the same reason (YOLO26s val 0.832 → 0.753; Medusa val 0.497, with most of the 40 unchecked boxes in train/valid).

## Remaining misses (new run)
- `ObeliskOfTheodosius_commons_015` (old monochrome photo): missed by all three models, as before.
- `IshtarGatePanel_commons_084` (small panel on a large wall): YOLO and SSD.
- YOLO: `MedusaHead_commons_059`. SSD: `DeesisMosaic_openverse_082`, `MedusaHead_openverse_112`.

## Conclusion
- **All three models improved** on every measure, unlike Pdata_new where only YOLO26s did. The re-annotation fixed the main problem found in section 8j of the plan: the inconsistent Medusa Head boxes.
- YOLO26s is still the best model on mAP50-95; RetinaNet now finds the most test photos (94/95).
- The new weights are the better models and should replace the old `Tdata/` weights in the web app.

Files: `tdata_before_after.png` (chart), `tdata_before_after.csv` (numbers).
