# 🛰️ MarsVision AI — Mars Crater Detection & Exploration

An end-to-end computer-vision platform that detects impact craters in Mars
orbital imagery, measures their diameters, maps their density, classifies
terrain, and writes a scientific summary — all running **100% locally** in a
friendly, animated desktop app.

**PyTorch · Ultralytics YOLOv11 · OpenCV · CustomTkinter · Streamlit**

![Detections on a held-out CTX scene](assets/app_detection.png)

---

## ✨ What it does

| Capability | How |
|---|---|
| 🔍 Crater detection | YOLOv11 fine-tuned on Mars orbital imagery |
| 📏 Diameter estimation | Pixel size × ground-sample-distance (m/px) |
| 📊 Statistics | Count, mean/median/max diameter, density per km² |
| 🌡️ Density heatmap | Gaussian KDE over detection centres |
| 🪐 Terrain classification | Texture/edge heuristics → rocky / dusty / canyon / cratered |
| 🧬 Scientific summary | Template-based NL generation (optional Claude API mode) |
| 🖥️ Desktop app | Monochrome animated GUI: scan-line sweep, count-up metrics, typewriter summary |

## 📈 Results (v0.2)

![v0.1 vs v0.2 on a held-out CTX scene](assets/before_after_v02.png)

v0.1 was trained on 47 images and **collapsed on real CTX orbital imagery**
(mAP@0.5 = 0.04). v0.2 fine-tunes it on the
[Mars Crater Catalogue](https://github.com/aliFrancis/mars-crater-catalogue)
— 12 NASA CTX scenes (2000×2000 px, 12.5 m/px) where every crater was marked
by six annotators. Only craters agreed on by ≥ 3 annotators are kept
(~4,200 boxes over 160 tiles of 640 px). Two whole scenes (MC11E-D, MC11E-K)
are **held out** — no tile from them is ever seen in training.

Scores on the held-out scenes (32 tiles, 227 craters):

| Metric | v0.1 | **v0.2** |
|---|---|---|
| Precision | 0.11 | **0.84** |
| Recall | 0.06 | **0.79** |
| mAP@0.5 | 0.04 | **0.84** |
| mAP@0.5:0.95 | 0.01 | **0.47** |

Other changes in v0.2:
- **Tiled inference** — large scenes are cut into overlapping 640 px windows
  and merged with a global NMS, so 5–10 px craters are no longer shrunk away.
- **Count-based density map** — one big crater no longer drowns out a field
  of small ones in "Where they cluster".
- Fixed colour order passed to YOLO (RGB → BGR) and a few summary-text typos.

Reproduce: `python scripts/prepare_ctx_catalogue.py <catalogue> data/processed/ctx`
then `python scripts/train.py --data data/processed/ctx/data.yaml` (40 epochs from v0.1 weights).

> ⚠️ **Limitations:** trained on CTX-like imagery (~5–15 m/px). Rover close-ups
> of rocks are out of domain and will produce false positives. Tiny craters
> (< 5 px) are still missed.

![The desktop app on a held-out CTX scene](assets/app_detection.png)

## 🏗️ Architecture

```
Upload ─► OpenCV preprocess ─► YOLOv11 detector ─► detections
                                                      │
        ┌──────────────┬─────────────┬───────────────┼──────────────┐
        ▼              ▼             ▼               ▼              ▼
   Diameters      Statistics     Density KDE     Terrain       Summary (NL)
        └──────────────┴─────────────┴───────────────┴──────────────┘
                                    ▼
                    Desktop GUI  /  Streamlit dashboard
```

```
├── app/
│   ├── desktop_app.py          # animated CustomTkinter GUI (primary)
│   └── streamlit_app.py        # web dashboard (alternative frontend)
├── configs/                    # config.yaml (all knobs) + data.yaml
├── scripts/
│   ├── setup_roboflow.py       # one-command dataset download & prep
│   ├── make_sample.py          # synthetic Mars image for instant testing
│   ├── train.py / evaluate.py / predict.py
├── src/marsvision/             # installable package
│   ├── detection/detector.py   # YOLO wrapper -> typed Detection objects
│   ├── analysis/               # statistics · heatmap · terrain · summary
│   └── utils/viz.py
└── tests/                      # pure-logic unit tests (no GPU needed)
```

## 🚀 Quickstart

```powershell
git clone https://github.com/<you>/marsvision-ai && cd marsvision-ai
python -m venv .venv && .\.venv\Scripts\Activate.ps1

# GPU build of PyTorch first (CUDA 12.1), then the rest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Try it immediately — no dataset needed (uses a synthetic Mars image)
python scripts/make_sample.py
python app/desktop_app.py
```

## 🎓 Reproduce the training

```powershell
# 1. Free API key from https://app.roboflow.com/settings/api → put in .env
copy .env.example .env

# 2. Download & prep the dataset (one command)
python scripts/setup_roboflow.py

# 3. Train (~2 min on an RTX 4060), evaluate, run
python scripts/train.py --data data/raw/mars-craters/data.yaml --epochs 100 --batch 16
python scripts/evaluate.py --data data/raw/mars-craters/data.yaml
python app/desktop_app.py
```

## 🧪 Tests

```powershell
pytest -q        # 6 pure-logic tests, no GPU or model download required
```

## 🔭 Roadmap

- [ ] Merge larger crater datasets (Robbins DB, additional Roboflow sets) → target mAP@0.5 ≥ 0.75
- [ ] Instance segmentation masks (`yolo11n-seg`)
- [ ] Crater age estimation from size–frequency distributions
- [ ] CNN terrain classifier (replace heuristics)
- [ ] 3-D crater visualization (depth from shadow)
- [ ] Interactive Mars map with detection overlays
- [ ] Packaged `.exe` release

## 📄 License

MIT — see [LICENSE](LICENSE).

## 🙏 Data & acknowledgements

- Training data: [Mars Craters dataset](https://universe.roboflow.com/sameeha-afrulbasha/mars-craters-gmd0q) (Roboflow Universe, CC BY 4.0)
- Detection: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- Demo imagery: ESA/DLR/FU Berlin Mars Express

---

**Data credit:** Mars Crater Catalogue — A. Francis et al., MSSL / ORBYTS,
CC BY 4.0 ([zenodo.org/records/3946647](https://zenodo.org/records/3946647)).
Imagery: NASA/JPL/MSSS CTX via the iMars project.
