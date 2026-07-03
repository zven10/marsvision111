# 🛰️ MarsVision AI — Mars Crater Detection & Exploration

An end-to-end computer-vision platform that detects impact craters in Mars
orbital imagery, measures their diameters, maps their density, classifies
terrain, and writes a scientific summary — all running **100% locally** in a
friendly, animated desktop app.

**PyTorch · Ultralytics YOLOv11 · OpenCV · CustomTkinter · Streamlit**

![Detections on Galle crater](assets/demo_detection.jpg)

*Model output on a held-out test image — Galle crater ("the happy face of Mars"),
imaged by ESA Mars Express.*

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

## 📈 Results (v0.1)

Trained on a small public dataset (47 train / 9 val images) as proof of concept:

| Metric | Score |
|---|---|
| Precision | **0.52** |
| Recall | **0.49** |
| mAP@0.5 | **0.45** |
| mAP@0.5:0.95 | **0.15** |
| Inference speed | **8.7 ms/image** (RTX 4060) |

> ⚠️ **Honest limitations:** the current model is data-limited — it misses
> whole-frame craters and struggles outside orbital imagery (a rover close-up
> of rocks will produce false positives — domain mismatch by design).
> Roadmap item #1 is merging larger datasets to push mAP@0.5 toward 0.75+.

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
