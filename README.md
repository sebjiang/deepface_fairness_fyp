# deepface_fairness_fyp

Final year project (MSISS, Trinity College Dublin): fairness and reliability of facial attribute analysis tools, using [DeepFace](https://github.com/serengil/deepface) as the case study.

DeepFace's age, gender and race predictions are often used as if they were ground truth, for example to measure demographic bias in images made by text to image models. This repo tests how far those labels can be trusted:

1. how accurate they are for different groups of people (race x gender x age)
2. whether the face detector changes the answer
3. what DeepFace says about AI generated (Gemini) faces
4. whether everyday image changes and framing change the labels
5. whether small adversarial changes (FGSM) can flip the labels
6. what an audit that trusts DeepFace would conclude

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The experiments use DeepFace's PyTorch backend. `src/utils.py` selects it, and the PyTorch weights download automatically on first run (about 1.6 GB for age, gender and race). `experiments/00_checks.py` confirms they give the same answers as the default ONNX weights.

## Data (not included)

* **FairFace**: images (padding 0.25) and `fairface_label_val.csv` from https://github.com/joojs/fairface, put in `data/fairface/`
* **UTKFace**: aligned and cropped faces from https://susanqq.github.io/UTKFace, put in `data/utkface/UTKFace/`
* **Gemini images**: `data/t2i/gemini/`, prompts listed in `data/t2i/PROMPTS.md`

Then build the balanced samples once:

```bash
python experiments/make_samples.py
```

This gives 1,400 FairFace validation images (adults, 100 per race x gender) and 1,582 UTKFace images (adults, up to 50 per race x gender x age band).

## Running

Run from the project root, in order (or all at once with `bash run_all.sh`):

| Script | What it does | Output |
|---|---|---|
| `00_checks.py` | checks my fast wrapper matches `DeepFace.analyze`, PyTorch vs ONNX, which layers the models share | `results/00_checks.txt` |
| `01_predict.py` | predictions for every sample image | `results/preds_*.csv` |
| `01_baseline.py` | accuracy by group, confusion matrix, age error | `results/01_baseline.md` |
| `01b_gender_why.py` | why women are misgendered (AUC, cut off, age, image quality) | `results/01b_gender_why.md` |
| `01c_fairness_criteria.py` | independence, separation, sufficiency (fairmlbook ch. 3) | `results/01c_fairness_criteria.md` |
| `01d_linked_errors.py` | are gender and race errors linked? | `results/01d_linked_errors.md` |
| `02_detectors.py`, `02b_detectors_results.py` | opencv vs retinaface vs yunet vs centerface | `results/02_detectors.md` |
| `03_t2i.py`, `03b_t2i_results.py` | Gemini portraits and the job counterfactual | `results/03_t2i.md` |
| `03c_no_face.py` | what DeepFace says when there is no face (`enforce_detection=False`) | `results/03c_no_face.md` |
| `04a_landmarks.py` | average eye and mouth positions, used to place the sunglasses and mask boxes | printed |
| `04_shifts.py`, `04c_shifts_results.py` | 17 everyday image changes (mirror, blur, jpeg, masks...) | `results/04_shifts.md` |
| `04b_zoom.py` | tighter and looser crops of the same faces | `results/04b_zoom.md` |
| `04d_context.py` | hair and surroundings vs face size | `results/04d_context.md` |
| `04e_expand.py` | DeepFace's `expand_percentage` option in the full pipeline | `results/04e_expand.md` |
| `05_fgsm.py`, `05b_fgsm_results.py` | FGSM attack on gender, race and age | `results/05_fgsm.md` |
| `05c_fgsm_pipeline.py` | FGSM on Gemini photos through the full pipeline (png and jpeg) | `results/05c_fgsm_pipeline.md` |
| `06_audit.py` | simulated audits with a known share of women, and a correction | `results/06_audit.md` |

Figures go to `results/figures/`. The background research is in `docs/background.md` and a short summary of every step is in `docs/overview.md`.

## Code

* `src/utils.py`: loads DeepFace's age, gender and race models and runs them in batches. The 13 convolutional layers are identical in the three models, so they run once per image (same answers as `DeepFace.analyze`; the speed gain depends on the machine, see `results/00_checks.txt`).
* `src/data.py`: loads the samples.
* `src/metrics.py`: accuracy with 95% confidence intervals (Wilson), confusion matrices, label shares.
* `src/plots.py`: shared figure style.
* `src/shifts.py`: the image changes used in step 4.
* `src/attack.py`: the FGSM attack used in step 5.
