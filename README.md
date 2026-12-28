# Automated Object Detection for Historical Artifacts

> **Capstone Project I (first capstone).** Senior graduation project.
>
> Utilizes the YOLO (You Only Look Once) real-time object detection architecture to rapidly locate, identify, and classify historical objects within physical galleries or digital archives.

![Home page of the web app](screenshots/website/01_home.png)

## Introduction

Museums hold thousands of objects, and identifying them in photos still mostly depends on a person who already knows the collection. This project asks whether a computer can do that job. You give it a photo or video of a famous artifact, and it should find the object and name it.

The project fine-tunes three object detectors on three artifact collections and compares them:

| Detector | Type | Starting weights |
|---|---|---|
| **YOLO26s** (Ultralytics) | one-stage, anchor-free | COCO-pretrained `yolo26s.pt` |
| **RetinaNet** (torchvision, ResNet-50 FPN) | one-stage, focal loss | COCO-pretrained |
| **SSD300** (torchvision, VGG16) | one-stage, single-shot | COCO-pretrained |

All three use **transfer learning**. They start from COCO weights, get a new 5-class head, and are trained on each collection separately. That gives **9 trained models** in total. For each model we keep the epoch with the best validation score.

Two local web apps built with FastAPI and React let anyone test a photo or video, with no Colab or code needed.

Two further experiments are included: **re-annotating** the Turkish and painting boxes by hand, and **training all three models the same way** (40 epochs, horizontal flips only) to see how much of YOLO's lead comes from its training setup.

## Demo video

▶ **[Watch the senior project test video](https://github.com/VALUESEAT/Automated-object-detection-for-historical-artifacts/releases/download/v1.0/senior_project_test_video.mp4)**

## The three collections

| Collection | Classes | Train / Val / Test images |
|---|---|---|
| **Egyptian artifacts** (Edata) | Golden Mask of Tutankhamun, Mummy of Ramses II, Narmer Palette, Sphinx, The Solar Boat of Khufu | 1832 / 526 / 264 |
| **Turkish artifacts** (Tdata) | Ishtar Gate Panel, Deesis Mosaic, Zoe Mosaic, Obelisk of Theodosius, Medusa Head | 673 / 192 / 95 |
| **Paintings** (Pdata) | Mona Lisa, Starry Night, Night Watch, Last Supper, Birth of Venus | 276 / 77 / 37 |

Sources:
- **Egyptian:** Roboflow Universe (*Egyptian Artifacts*, CC BY 4.0).
- **Turkish and Paintings:** openly licensed photos from Wikimedia Commons and Openverse. They were pre-labelled with an open-vocabulary detector (YOLO-World + CLIP), checked by eye, and later **re-annotated by hand** (see below). Licence logs are in `results/<collection>/licence_log.csv`.
- **Splits:** images were split by source photo, so near-identical copies of one photo never end up in both training and testing.

## Results (test set)

| Collection | Metric | YOLO26s | RetinaNet | SSD300 |
|---|---|---|---|---|
| Egyptian artifacts | mAP50-95 | **0.832** | 0.783 | 0.686 |
| | mAP50 | **0.965** | 0.936 | 0.936 |
| Turkish artifacts | mAP50-95 | **0.794** | 0.726 | 0.657 |
| | mAP50 | **0.998** | 0.995 | 0.965 |
| Paintings | mAP50-95 | **0.846** | 0.757 | 0.727 |
| | mAP50 | 0.992 | 0.964 | **1.000** |

Turkish artifacts and Paintings are the re-annotated versions. YOLO26s has the highest mAP50-95, the main score, on every collection, so the main web app uses it.

Test photos with every artifact found (right name, box overlap at least 50%, confidence at least 0.25):

| Collection | YOLO26s | RetinaNet | SSD300 |
|---|---|---|---|
| Egyptian (264 photos) | 250 | **258** | 249 |
| Turkish (95 photos) | 92 | **94** | 91 |
| Paintings (37 photos) | 36 | 36 | **37** |

RetinaNet finds slightly more photos, but its boxes fit less tightly, and it draws more extra boxes where there is no artifact. The confusion matrices below show this.

| Test mAP50-95 | Test mAP50 |
|---|---|
| ![](results/test_evaluation/map_charts/test_mAP50-95.png) | ![](results/test_evaluation/map_charts/test_mAP50.png) |

**Confusion matrices of all 9 models on the test sets** (rows: true artifact, columns: prediction; the bottom row counts boxes drawn where there is no artifact):

![Egyptian](results/test_evaluation/confusion_matrices/Edata_all_models.png)
![Turkish](results/test_evaluation/confusion_matrices/Tdata_all_models.png)
![Paintings](results/test_evaluation/confusion_matrices/Pdata_all_models.png)

Full numbers, including precision, recall, best epoch and per-class scores, are in `results/<collection>/summary.csv`. The matrices of each single model and their numbers are in [`results/test_evaluation/`](results/test_evaluation).

## Further research 1: re-annotating the labels by hand

The first Turkish and painting boxes were proposed automatically, and they were not drawn the same way every time: some Medusa Head boxes covered only the head, others the head and the column under it. I redrew **206 Turkish boxes** (131 of them Medusa heads) and **61 painting boxes** by hand and retrained all three models with the same settings. The test photos stayed the same.

To compare fairly, the old and the new models were both graded on the same corrected test boxes (test mAP50-95):

| Collection | YOLO26s | RetinaNet | SSD300 |
|---|---|---|---|
| Turkish | 0.741 → **0.796** | 0.688 → **0.727** | 0.597 → **0.657** |
| Paintings | 0.822 → **0.855** | 0.811 → 0.767 | 0.789 → 0.727 |
| Medusa Head only | 0.361 → **0.731** | 0.331 → **0.672** | 0.245 → **0.549** |

All three models improved on the Turkish artifacts, and the Medusa score about doubled for every model, so the weak class was a label problem, not a model problem. On the paintings only YOLO26s improved; with 37 test photos, one photo moves the score by about 0.03.

The same test photo in the three-model web app (Turkish models only), before and after:

| Before (old labels): one tall box over the head and the column | After (relabelled): the box covers the head |
|---|---|
| ![](screenshots/medusa_before_after/before_old_labels.png) | ![](screenshots/medusa_before_after/after_relabelled.png) |

Details: [`results/reannotation/`](results/reannotation).

## Further research 2: training the three models the same way

In the main runs the training was not equal: YOLO26s trained for up to 100 epochs with the Ultralytics augmentation (mosaic, scaling, colour changes, flips), while RetinaNet and SSD300 trained for 15 epochs on the Egyptian set with horizontal flips only. So all three were trained again on the **Egyptian collection** (the biggest) for **exactly 40 epochs each, with horizontal flips only** and no early stopping, using [`notebook/senior_project_all_three_models_40.ipynb`](notebook/senior_project_all_three_models_40.ipynb).

| Model | Test mAP50-95, first run → equal training | Test mAP50, first run → equal training | Boxes right (of 273) |
|---|---|---|---|
| YOLO26s | 0.828 → **0.783** | 0.964 → **0.944** | 257 |
| RetinaNet | 0.777 → **0.781** | 0.931 → **0.941** | **267** |
| SSD300 | 0.686 → **0.715** | 0.936 → **0.941** | 259 |

(All six models scored the same way on the local PC, so the first-run numbers differ slightly from the Colab table above.)

With the same training, **YOLO26s and RetinaNet are almost equal** on mAP50-95 (0.783 vs 0.781) and the three models are within 0.003 on mAP50. Most of YOLO's lead in the main results therefore comes from its stronger augmentation and longer training. SSD300 stays last on mAP50-95 because of its 300-pixel input. RetinaNet finds the most boxes; YOLO misses more but draws fewer extra boxes.

| Test mAP50-95 | Test mAP50 |
|---|---|
| ![](results/equal_training_40epochs/map_charts/test_mAP50-95.png) | ![](results/equal_training_40epochs/map_charts/test_mAP50.png) |

![Equal training confusion matrices](results/equal_training_40epochs/confusion_matrices/Edata_all_models_40ep.png)

Details and training logs: [`results/equal_training_40epochs/`](results/equal_training_40epochs).

## The web apps

**Main app** (`webapp/`, port 8000). It runs YOLO26s for each collection and keeps the most confident answer. You can drop a photo or video, or pick a photo from the scrollable **photo tray** (mouse wheel scrolls it sideways; one tab per collection).

**Three-model app** (`webapp/backup_three_models/`, port 8010). It runs YOLO26s, RetinaNet and SSD300 side by side and adds:
- a **Collection** selector (Auto, Egyptian, Turkish or Paintings),
- **History**, which checks every test photo,
- **Scores**, which shows the training results,
- the same photo tray.

![Three-model app with the photo tray](screenshots/website/04_three_models_photo_tray.png)

| Home page | Scroll overview |
|---|---|
| ![](screenshots/website/01_home.png) | ![](screenshots/website/02_scroll_overview.jpg) |

**History page.** Each collection's test photos are checked by the detectors trained on it.

![](screenshots/website/03_history_summary.png)

### Detections (YOLO26s vs RetinaNet vs SSD300)

![Golden Mask](screenshots/detections/1_golden_mask.png)
![Sphinx](screenshots/detections/2_sphinx.png)
![Medusa](screenshots/detections/3_medusa.png)
![Mona Lisa](screenshots/detections/4_mona_lisa.png)
![Night Watch](screenshots/detections/5_night_watch.png)

### Scores page

![Egyptian test scores](screenshots/scores/egyptian_test.png)
![Turkish test scores](screenshots/scores/turkish_test.png)
![Paintings test scores](screenshots/scores/paintings_test.png)

The validation-set versions are in [`screenshots/scores/`](screenshots/scores).

## Known limitation

Each detector only knows the five artifacts of its own collection and has no "unknown" answer. When the app tries all three collections and keeps the most confident answer, a detector can be very sure about an artifact from another collection: for example, the Egyptian model calls some Medusa heads "Mummy of Ramses II" at 93-96%. On the 237 distinct test photos the right collection is picked for 220. One model trained on all 15 artifacts together is the natural next step.

## Repository layout

```
notebook/
  senior_project_all_models.ipynb          trains and evaluates the 3 models on a collection (main runs)
  senior_project_all_three_models_40.ipynb equal training: 40 epochs, flips only, for all 3 models
webapp/
  server/                 FastAPI engine of the main app (YOLO26s) + photo tray (picker.py)
  frontend/               React + Vite page of the main app
  backup_three_models/    three-model app: server/, frontend/, start_three_models.bat
  picker_photos/          your own photos for the photo tray (Edata/, Tdata/, Pdata/)
  demo/dupe_check.py      makes sure new test photos are not duplicates of training images
  start.bat               one-click start of the main app on Windows
evaluation/               scripts that make the confusion matrices, mAP charts and report figures
tools/                    dataset collection, pre-labelling and review scripts
results/
  <collection>/           data.yaml, summary.csv, per-epoch logs, YOLO curves, test photo check, licence logs
  test_evaluation/        test-set confusion matrices and mAP charts of all 9 models
  reannotation/           before/after the hand re-annotation (Turkish and Paintings)
  equal_training_40epochs/ the equal-training comparison on the Egyptian collection
screenshots/              web app, detection, score and Medusa before/after screenshots
```

## Running it

**Trained weights and datasets are not included in this repository.** The weights are available on request. You can also train your own with the notebook and place them here:

```
<project>/<collection>/runs/<yolo26s|retinanet|ssd300>/weights/best.pt
<project>/<collection>/data/data.yaml          (and data/test/ for the History page)
```

Then:

```bash
pip install -r requirements.txt

# main app (YOLO26s), http://127.0.0.1:8000
cd webapp/frontend && npm install && npm run build && cd ..
cd server && uvicorn app:app --port 8000        # or webapp/start.bat on Windows

# three-model app, http://127.0.0.1:8010
cd webapp/backup_three_models/frontend && npm install && npm run build && cd ..
cd server && PROJECT_ROOT=../../.. uvicorn app:app --port 8010   # or start_three_models.bat
```

You can set `PROJECT_ROOT` if your weights live somewhere else.

## Training

Open `notebook/senior_project_all_models.ipynb` in Google Colab with a GPU runtime and choose the collection in the CONFIG cell. The first cell installs everything. The notebook trains YOLO26s, RetinaNet and SSD300 and writes a `summary.csv` with the validation and test scores. An interrupted run continues from its last epoch.

`notebook/senior_project_all_three_models_40.ipynb` is the equal-training version. It can also run **without Google Drive**: set `NO_DRIVE = True`, upload one zip with the data (and any unfinished run), and the last cell downloads the results.

## Credits

- Egyptian Artifacts dataset: Roboflow Universe, CC BY 4.0.
- Turkish artifact and painting photos: Wikimedia Commons and Openverse contributors (see licence logs).
- Background art in the web app: Cabanel's *The Fallen Angel* and Giordano's *The Fall of the Rebel Angels* (public domain), plus coin photos on Wikimedia Commons (see `tools/background_art_credits.json`).
- Test photo credits: `webapp/demo/credits.json`.
