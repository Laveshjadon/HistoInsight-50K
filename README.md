# HistoInsight-50K

**Finding tumor and counting cells in huge cancer pathology slides, using deep learning.**

![Live nuclei demo](docs/images/demo_nuclei.jpg)
*The live demo on a lymph node tissue patch: input on the left, nuclei found by the trained model on the right (blue = immune cells, green = stromal, red = tumor). See [Live demo](#live-demo).*

---

## The problem (in simple words)

When a doctor checks for cancer, a piece of tissue is put on a glass slide and scanned. The scan is **huge**, around **50,000 x 50,000 pixels** (more than 2 billion pixels). That's too big to load into memory, and running a deep learning model on every pixel at full zoom would take far too long.

**My idea:** do it like a pathologist does.
1. Look at the whole slide at **low zoom** and find where the tumor probably is.
2. **Zoom in only on those areas** and find every cell nucleus.
3. Turn the cells into **numbers** a doctor cares about.

This way the expensive high-zoom model skips about **90% of the tissue**.

---

## Tech stack

| Area | Tools |
| :--- | :--- |
| Language | Python |
| Deep learning | PyTorch, torchvision, U-Net (segmentation-models-pytorch) |
| Image processing | OpenCV, OpenSlide, scikit-image |
| Cell graph and math | SciPy (Delaunay triangulation), NumPy, Pandas |
| Backend and app | FastAPI, Streamlit, SQLAlchemy (SQLite / PostgreSQL) |
| Deployment | Docker |
| Datasets | PatchCamelyon, PanNuke, CAMELYON16 |

---

## How it works

![Pipeline](docs/images/pipeline.jpg)

### Step 1: Find the tissue and fix the colors
Most of a slide is empty glass, so I throw it away first.
- **Tissue mask:** I convert the image to **HSV** color space. Tissue is colorful (high saturation) and glass is grey, so **Otsu thresholding** on saturation separates them.
- **Color normalization:** different hospitals and scanners stain slides slightly differently. **Macenko normalization** makes all slides look alike, so the model isn't confused by color. A simpler brightness-only option (`--normalization hsv`) is also available: it works in **HSV color space**, rescales the brightness of tissue pixels to a fixed reference, and keeps hue and saturation.
- **Reproducible:** the same patch always gives the same output, which I checked by running the normalizer twice and comparing the results.

![Preprocessing](docs/images/preprocessing.jpg)
*Left to right: the slide, the tissue mask, a raw patch, the same patch after Macenko normalization.*

Code: [src/01_preprocessing.py](src/01_preprocessing.py)

### Step 2: Scan for tumor at low zoom (10x)
- A small, fast **U-Net with a MobileNetV2 encoder** gives every tile a tumor score.
- Only tiles scoring above **0.65** go to the next step. On the test slide, that meant **skipping about 90% of the tissue**.

![Tumor heatmap](docs/images/tumor_heatmap.jpg)
*The model's tumor heatmap. The green line is the tumor outlined by a real pathologist, and they line up.*

Code: [src/02_tumor_detect.py](src/02_tumor_detect.py)

### Step 3: Find every nucleus at high zoom (40x)
- A bigger **U-Net with a ResNet34 encoder** (HoVer-Net style) predicts 3 things for each pixel:
  1. Is it part of a nucleus?
  2. Which of 5 cell types is it (tumor, immune, connective, dead, epithelial)?
  3. Distance maps that show where one nucleus ends and the next begins.
- **Watershed** uses those distance maps to separate nuclei that touch.
- **Image to tensor:** images are stored as height x width x channels (**HWC**), but PyTorch expects channels first (**CHW**). torchvision's `to_tensor` converts each patch to CHW and scales pixels to 0-1, then ImageNet mean and std normalization is applied.
- Results are saved as **GeoJSON**, so they open in QuPath (a pathology tool).

![Nuclei](docs/images/nuclei_segmentation.jpg)
*Left: raw tissue. Right: nuclei found by the model, colored by cell type.*

Code: [src/03_nuclei_seg.py](src/03_nuclei_seg.py)

### Step 4: Turn cells into numbers
- I connect neighboring nuclei with **Delaunay triangulation**, which gives a graph of cells.
- From that graph I compute:
  - **Tumor cellularity:** what share of cells are tumor cells.
  - **TIL score:** how often immune cells (lymphocytes) sit close to tumor cells (within 50 µm). More immune cells near the tumor often means the body is fighting it.

![Cell graph](docs/images/cell_graph.jpg)
*Red = tumor cells, blue = immune cells, green lines = a tumor cell and an immune cell close together.*

Code: [src/04_quantification.py](src/04_quantification.py)

### Step 5: Web app
- A **FastAPI** backend runs the analysis in the background. You start a job and check on it, because a full run takes minutes.
- A **Streamlit** dashboard and a zoomable slide viewer show the results.
- Every run is saved in an **audit log** (SQLite/PostgreSQL), so each result can be traced to its slide and model version.
- The whole thing runs in **Docker**.

![Viewer](docs/images/viewer.jpg)
*The viewer: zoom into the whole slide, with the tumor heatmap and nuclei on top.*

Code: [src/app.py](src/app.py), [src/pipeline.py](src/pipeline.py), [src/dashboard.py](src/dashboard.py)

---

## Results

I tested on **`test_001` from CAMELYON16**, a lymph node slide of **86,016 x 89,600 pixels** that the model never saw during training.

| What I measured | Result |
| :--- | :--- |
| Tumor detection vs the pathologist's outline | **AUC 0.998** (catches 95.4% of tumor tiles) |
| Tissue skipped before the slow 40x step | **90.5%** (kept 132 of 1,383 tiles) |
| Nuclei found | **26,340** |
| Tumor cellularity | **54.1%** |
| Time for a full slide (laptop GPU, RTX 5050) | **about 5 minutes** |

### Each model on its own

![Validation](docs/images/validation.jpg)

| Model | Trained on | Tested on | Score |
| :--- | :--- | :--- | :--- |
| Tumor detector (MobileNetV2 U-Net) | PatchCamelyon | PCam test set (32,768 patches) | **AUC 0.963**, 0.967 with test-time augmentation |
| Nuclei model (ResNet34 U-Net) | PanNuke folds 1 and 2 | PanNuke fold 3 (2,722 tiles) | **bPQ 0.555** (up from 0.425 in v1) |

**bPQ (panoptic quality)** checks two things at once: did the model find each nucleus, and did it outline it well? Published HoVer-Net scores about 0.66, so my model is decent but not state of the art.

**What improved the nuclei model the most:** giving it a separate output just for "is this a nucleus?". Before that, it drew nuclei about 24% too big. More training data, color augmentation and extra weight on rare cell types also helped.

---

## Why a 2D U-Net and not a 3D V-Net?

**V-Net** is a well-known model for 3D medical scans like MRI and CT. I compared it with my 2D U-Net before choosing:

| Model | Input | Parameters | Memory per input | Time per pixel |
| :--- | :--- | :--- | :--- | :--- |
| **2D U-Net (ResNet34), used** | 256 x 256 tile | **24.4 M** | 130 MB | 1x |
| 3D V-Net | 16 x 128 x 128 stack | 65.2 M | 339 MB | ~1.8x |

**Why I chose 2D:**
1. A pathology slide is **one flat 2D section**. A 3D model would need a stack of aligned slices, which this data doesn't have.
2. V-Net has **2.7x more parameters** and takes **about 1.8x the CPU time per voxel**.

*Note: this compares computational cost only (untrained models, random inputs, laptop CPU, median of 10 runs). It doesn't measure accuracy.*

Run it yourself (no data needed): `python src/compare_unet_vnet.py`

---

## Live demo

A small web demo runs the **trained nuclei model** on CPU: pick the sample tissue patch or upload your own, and it outlines every nucleus and colors it by cell type. It also shows how the pipeline works and the results above.

The screenshot at the top of this page shows the demo; here are its counts for the same patch:

![Demo counts](docs/images/demo_counts.jpg)
*The counts for the same patch: 311 nuclei found in about 1 second on CPU, mostly immune cells, as expected in a lymph node.*

```bash
streamlit run demo/streamlit_app.py
```

The full pipeline needs a GPU and gigapixel slides, so the demo covers the 40x nuclei step only. It is set up for Streamlit Community Cloud (main file path: `demo/streamlit_app.py`), with its own lightweight `demo/requirements.txt`.

---

## Project structure

```
HistoInsight-50K/
├── src/
│   ├── 01_preprocessing.py     # Step 1: tissue mask + color normalization
│   ├── 02_tumor_detect.py      # Step 2: tumor scan at 10x
│   ├── 03_nuclei_seg.py        # Step 3: nuclei segmentation at 40x
│   ├── 04_quantification.py    # Step 4: cell graph + numbers
│   ├── pipeline.py             # runs steps 1-4 together
│   ├── app.py                  # FastAPI backend
│   ├── dashboard.py            # Streamlit dashboard
│   ├── train_tumor_10x.py      # trains the tumor model
│   ├── train_nuclei_40x.py     # trains the nuclei model
│   ├── eval_camelyon_slide.py  # scores tumor detection against the pathologist
│   ├── eval_nuclei_pq.py       # scores the nuclei model (PQ)
│   └── compare_unet_vnet.py    # 2D U-Net vs 3D V-Net comparison
├── demo/
│   ├── streamlit_app.py        # live nuclei demo for Streamlit Cloud
│   ├── requirements.txt        # lightweight CPU-only requirements for the demo
│   └── sample_patch.jpg        # sample tissue patch
├── models/                     # trained model weights
├── docs/images/                # pictures used in this README
├── Dockerfile
└── requirements.txt
```

---

## How to run it

**1. Install**
```bash
git clone https://github.com/laveshjadon/HistoInsight-50K.git
cd HistoInsight-50K
pip install -r requirements.txt
```

**2. Download the demo slide** (public CAMELYON16 data, about 1.5 GB)
```bash
curl -L --create-dirs -o data/sample_slides/test_001.tif https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/images/test_001.tif
curl -L --create-dirs -o data/annotations/test_001.xml https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/annotations/test_001.xml
```

**3. Start the app**
```bash
uvicorn src.app:app --port 8000
streamlit run src/dashboard.py
```
Open <http://localhost:8501>, pick a slide and press **Run analysis**.

**Or run each step by hand:**
```bash
S=data/sample_slides/test_001.tif
python src/01_preprocessing.py $S
python src/02_tumor_detect.py $S                         # add --normalization hsv for the brightness-only option
python src/eval_camelyon_slide.py $S data/annotations/test_001.xml
python src/03_nuclei_seg.py $S --max-rois 100
python src/04_quantification.py $S
```

**Or with Docker:**
```bash
docker build -t histoinsight .
docker run -p 8000:8000 -v "$(pwd)/data:/app/data" histoinsight
```

**To retrain the models**, download the Kaggle datasets listed under Data, extract them to `data/pcam`, `data/pannuke`, `data/pannuke2` and `data/pannuke3`, then run:
```bash
python src/train_tumor_10x.py --epochs 5
python src/train_nuclei_40x.py --epochs 40
python src/eval_nuclei_pq.py --tune   # tune the watershed on the hold-out set
python src/eval_nuclei_pq.py          # final score on PanNuke fold 3
```

### API endpoints

| Endpoint | What it does |
| :--- | :--- |
| `GET /health` | Is the server running? |
| `GET /api/v1/slides` | List the available slides |
| `POST /api/v1/analyze/{slide}` | Start an analysis and get a `job_id` back |
| `GET /api/v1/jobs/{job_id}` | Check if the job is queued, running, done or failed |
| `GET /api/v1/slides/{slide}/results` | Get the numbers and result images |
| `GET /api/v1/audit-logs` | See past runs |

---

## Limitations (being honest)

- **The nuclei model is below the best published model** (0.555 vs about 0.66 bPQ). Dead cells are the hardest type.
- **The slide-level results come from one slide.** More slides are needed before trusting them in general.
- **The tumor model only knows lymph node cancer.** Its scores mean nothing on other tissue types.
- **There is no risk score yet.** The XGBoost code is there, but training it needs patient outcome data, which I don't have.

## What I learned

- How to work with images too big for memory, using **tiles and a coarse-to-fine approach**.
- How to **separate touching objects** with distance maps and watershed.
- That **one design choice** (a separate "is this a nucleus?" output) can matter more than more training.
- How to turn a model into a **usable app**: background jobs, an API, a dashboard and Docker.

---

## Data

- [PatchCamelyon](https://www.kaggle.com/datasets/andrewmvd/metastatic-tissue-classification-patchcamelyon) trains the tumor detector.
- PanNuke folds [1](https://www.kaggle.com/datasets/andrewmvd/cancer-inst-segmentation-and-classification), [2](https://www.kaggle.com/datasets/andrewmvd/cancer-instance-segmentation-and-classification-2) and [3](https://www.kaggle.com/datasets/andrewmvd/cancer-instance-segmentation-and-classification-3) train and test the nuclei model (CC BY-NC-SA 4.0, non-commercial use only).
- [CAMELYON16](https://camelyon16.grand-challenge.org/) provides the test slide and the pathologist's annotation (CC0).

Slides and datasets are downloaded separately and are not part of this repository.

## License

The code is under the [MIT License](LICENSE), copyright 2026 Lavesh Jadon. The datasets have their own licenses, listed above.
