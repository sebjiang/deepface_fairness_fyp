# Overview of the experiments

A brief description of the purpose of each experiment. The numbers are from the `experiments/` scripts and the complete tables are in `results/`. A background on DeepFace creation and training can be found in `docs/background.md`.

## Setup

DeepFace 0.0.102 where the age, gender and race models are computed using the PyTorch backend (the same as the default ONNX models, tested at step 0). Datasets used: 1,400 validation images from FairFace (100 images per race/gender, 7 racial groups), 1,582 images from UTKFace (4 racial groups * gender * 4 age groups) and 18 generated images using Gemini. Accuracies are reported with 95% Wilson intervals.

## Questions of research

1. What is the accuracy of labels for gender, race and age for each of the groups?
2. If the labels are used to audit the dataset, what level of inaccuracy of the audit can be expected?
3. Does changing pipeline parameters (face detector, face aligner, face cropper) change the labels?
4. Are the labels stable to usual transformations of images and equally stable for all groups?
5. Are labels sensitive to adversarial transformations (FGSM) and is that stable through whole pipeline?
6. Is DeepFace consistent in processing AI generated faces?

## Step 0: sanity checks (`00_checks.py`)

Checks my implementation of batching is giving me the same results as `DeepFace.analyze`. Checks PyTorch and ONNX version of the model give the same results. Shows the age, gender and race models have the same 13 convolutional layers, so it's one trunk of VGG-Face model.

## Step 1: accuracy per group (`01_baseline.py`, `01b` to `01d`)

Men are recognized accurately between 99%-100% of the time, and women 17% (black race), up to 71% (Asian East) on FairFace data set. Race classification is 63.5% and is poorest for latino and middle eastern race identification. The age misclassification increases from around 4 years for age groups 18 to 29, up to 31 years for over 60.

01b investigates why the woman is misidentified. Mostly, there is an issue of misplaced 0.5 threshold. Further, the algorithm struggles to separate black women and men (ROC-AUC = 0.73). In 01c we put our findings into the context of fairmlbook's terminology (independence, separation, sufficiency). Finally, we analyze 01d if the mistakes in gender and race identification overlap and they do not, in any consistent way.

## Step 2: face detecting algorithms (`02_detectors.py`, `02b`)

The identical set of images analyzed by four detectors. By default, opencv detector does not detect 37% of FairFace faces and under-represents various groups disproportionately. There is an agreement of race label among all four algorithms just in 69% of cases.

## Step 3: AI generated faces (`03_t2i.py`, `03b`, `03c`)

Twelve Gemini portraits where race and gender were provided in the prompt, along with six job images using the same face. In three out of six cases, the woman was labeled as Man. 3c is what happens when there is no face at all: using `enforce_detection=False`, DeepFace still gives back a label, usually white man.

## Step 4: image shifts (`04_shifts.py`, `04a` to `04e`)

700 images from the FairFace dataset were shifted in 17 different ways (mirror, shift, rotate, blur, noise, JPEG compression, resolution, gray scale, black boxes on the eye and mouth). Mirror image shifts changed the race assignment for 25%. In case of lack of detail the most likely gender flip is from woman to man.

4b and 4d study framing. Tight crop decreases the accuracy rate for women from 54% to 1.5%. Increasing the head space (a smaller face in the frame) makes it go up to 76%, but hiding the hair while keeping the face size unchanged does not affect much. Face size is the key factor there. 4e examines the expansion option of the DeepFace algorithm (`expand_percentage`). With parameter equal 20 it changes women's accuracy rate from 64% to 74% without decreasing men's one (exact McNemar test, p = 0.008).

## Step 5: adversarial attack (`05_fgsm.py`, `05b`, `05c`)

FGSM on 350 images of FairFace dataset. Changing pixel value by one half of the brightness level changes the race assignment of 71% of faces and gender of 71% of women. 5c applies the attack to Gemini dataset images, writes them into PNG and JPEG files, and analyzes them with a pipeline. At value eps 2 the gender still flips for 42% of them.

## Step 6: audit simulation (`06_audit.py`)

Generates image samples where 50% are female in all races and sees what DeepFace reports (anywhere between 9% for Black and 35% for East Asians, a gap that doesn't exist), and a general adjustment (Rogan Gladen) needs a labelled dataset of a sufficient size.

## Limitations

Labels are subjective perceptions of annotators; gender is strictly binary. All categories have around 100 images each, thus minor fluctuations should not be over interpreted. FairFace is the best case for race since DeepFace race model was trained using this dataset. The Gemini dataset is relatively small and DeepFace was tested in one version.

## Running it

`bash run_all.sh` runs all the experiments in the sequence (first three are commented out in the list). Results are saved in `results/` and figures in `results/figures/`.
