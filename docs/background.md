# DeepFace background check (notes)

Working notes for the literature review and the "how was it built / what data / what problems" questions from the first supervisor meeting. Facts marked **(checked)** were verified directly in the code or the model weights (`experiments/00_checks.py`, output in `results/00_checks.txt`).

## 1. What DeepFace is

* Open source Python library by Sefik Ilkin Serengil (with Alper Ozpinar), installed with `pip install deepface`. Version used here: **0.0.102**.
* Does three things: face detection, face recognition (verify / find, wrapping VGG-Face, FaceNet, ArcFace, etc.) and facial attribute analysis (age, gender, race, emotion) through `DeepFace.analyze()`.
* Runs on ONNX Runtime by default, with TensorFlow or PyTorch as options. **(checked)** The PyTorch and ONNX weights give the same answers: on 40 FairFace images the largest difference in any probability was 0.000002 and the top class was identical for every image.
* Papers to cite:
  * Serengil and Ozpinar (2020), *LightFace: A Hybrid Deep Face Recognition Framework*, ASYU conference (the recognition part).
  * Serengil and Ozpinar (2021), *HyperExtended LightFace: A Facial Attribute Analysis Framework*, ICEET 2021, IEEE, doi 10.1109/ICEET53442.2021.9659697 (the age / gender / race / emotion part).
  * The training details below come from the author's blog posts linked from the README (sefiks.com), which are the most detailed primary source.

## 2. How the attribute models were built

**The pipeline inside `DeepFace.analyze(img)`**

1. Detect the face. **(checked)** The default detector is `opencv`, which is the old Haar cascade (Viola Jones), not RetinaFace. Default `enforce_detection=True` means an error is raised if no face is found. This is why the cartoon image failed: no face detected, so no prediction.
2. Align (rotate so the eyes are level), crop the face.
3. Resize to 224 x 224, padding with black to keep the aspect ratio, scale pixels to 0 to 1, BGR channel order.
4. Run the age, gender, race (and emotion) models.

**Age, gender and race are three copies of one network**

* All three are VGG-Face (Parkhi, Vedaldi and Zisserman 2015) with transfer learning. VGG-Face was originally trained to recognise 2,622 celebrities from about 2.6 million images.
* **(checked)** All 13 convolutional layers have *identical* weights in the age, gender and race models. Only the last two fully connected layers (fc6, fc7) and the output layer were retrained for each task. So the three predictions all come from the same frozen celebrity face features. Each model has 134.3 million parameters.
* Consequence 1: errors in the three attributes are likely to be linked (the same features drive all three).
* Consequence 2: a change that disturbs the shared features (e.g. an adversarial attack on gender) may also move race and age. Tested in step 5.

| Attribute | Output | Training data | Reported performance |
|---|---|---|---|
| Age | 101 classes (0 to 100); final age = expected value over the classes (the DEX method of Rothe et al.) | Wikipedia part of IMDB-WIKI only, 22,578 images after cleaning, 70/30 split | "about ±4.65 years" on own split; MAE 7.89 on the ChaLearn apparent age set |
| Gender | Woman / Man | same Wikipedia images | 97.44% accuracy on own split |
| Race | asian, indian, black, white, middle eastern, latino hispanic | FairFace training set (86K images); East Asian and Southeast Asian merged into "asian" | 68% accuracy on FairFace validation set |
| Emotion | 7 classes | FER2013 (48 x 48 grayscale) | about 57% test accuracy |

Notes on the table:

* **Gender training data was about 70% men.** The blog's own confusion matrix for the gender test split has 4,604 + 72 = 4,676 men and 1,873 + 98 = 1,971 women. The training split comes from the same data, so the model learned with a strong male majority.
* The age "±4.65" is a loose statement in the blog, not a properly reported MAE. The ChaLearn MAE of 7.89 is the more honest number.
* Sources disagree on the race training data: Fournier-Montgieux et al. (2025) describe it as FairFace + UTKFace merged, but the author's blog says he tried the merge and chose FairFace alone. The blog is the primary source.
* The race model's reported 68% was measured on the FairFace validation set, which is the same set used as a benchmark here (step 1). So it is an "in distribution" test for race and the best case for DeepFace.

## 3. What data it was trained on (and why that matters)

* **IMDB-WIKI** (Rothe, Timofte and Van Gool): celebrity photos from IMDb and Wikipedia. Age is computed as photo year minus birth year, so labels are noisy (wrong dates, old photos). Celebrities are not the general public (professional photos, make up, younger looking). Only the Wikipedia part was used for DeepFace.
* **VGG-Face identities**: celebrities scraped from the web. The racial makeup of VGG-Face itself is not reported in the paper. For comparison, Wang et al. (2019, RFW paper) report that other big face datasets are mostly Caucasian: CASIA-WebFace 84.5%, VGGFace2 74.2%, MS-Celeb-1M 76.3%.
* **FairFace** (Karkkainen and Joo 2021): 108,501 images, mostly from YFCC-100M Flickr, balanced over 7 race groups. Race, gender and age group were labelled by Amazon Mechanical Turk workers (3 per image, majority vote). So the labels are *perceived* race and gender, not self identified. Gender is binary.
* **FER2013**: images found by Google image search, labelled with 7 basic emotions; low resolution and noisy. Whether emotions can be read from faces at all is contested (Barrett et al. 2019).

## 4. Known problems from the literature

* **Gender Shades** (Buolamwini and Gebru 2018): commercial gender classifiers had error rates up to 34.7% for darker skinned women and at most 0.8% for lighter skinned men. Starting point for intersectional evaluation (race x gender together).
* **DeepFace used as a "ground truth" labeller in research:**
  * Dominguez-Catena, Paternain and Galar used DeepFace (with FairFace) to estimate age, gender and race in a sample of LAION-5B. They did not validate DeepFace on their images and note that DeepFace reported a much higher share of men (over 70%) than FairFace's classifier (57 to 61%).
  * Zameshina, Teytaud and Najman (2023), *Diverse Diffusion*: used DeepFace to detect gender in generated images to measure diversity.
  * Doh, Gulati, Canali and Oliver: applied DeepFace to Stable Diffusion faces. With neutral prompts, DeepFace's gender accuracy was 51.1% for women vs 99.6% for men (SD 2.1), and only 32.5% for Black women.
  * Fournier-Montgieux et al. (2025), *Reliable and Reproducible Demographic Inference for Fairness in Face Analysis*: DeepFace ethnicity accuracy about 82% on BFW / RFW and a very large gender bias score.
* **Survey of T2I bias evaluation** (Wan et al. 2024): many papers label generated images with classifiers (DeepFace, FairFace, CLIP). The survey warns this "will inevitably risk propagating their bias" into the evaluation.
* **Adversarial examples** (Goodfellow, Shlens and Szegedy 2015): a single gradient step (FGSM) with a change too small to see can flip a CNN's prediction. Used in step 5.

## 5. Things to keep in mind when writing

* Everything measured here is agreement with dataset labels, which are themselves perceived categories (annotators or, for UTKFace, an algorithm checked by a person). This is a limitation to state, not a reason to stop.
* UTKFace labels were "estimated through the DEX algorithm and double checked by a human annotator" (UTKFace website). DeepFace's age model also uses the DEX idea, so UTKFace ages are not fully independent of the method being tested.
* Binary gender and fixed race categories are built into DeepFace. People who do not fit the categories cannot be labelled correctly at all.

## Sources

* DeepFace repository and README: https://github.com/serengil/deepface
* Race model blog post: https://sefiks.com/2019/11/11/race-and-ethnicity-prediction-in-keras/
* Age and gender blog post: https://sefiks.com/2019/02/13/apparent-age-and-gender-prediction-in-keras/
* Emotion blog post: https://sefiks.com/2018/01/01/facial-expression-recognition-with-keras/
* HyperExtended LightFace: https://doi.org/10.1109/ICEET53442.2021.9659697
* LightFace: https://ieeexplore.ieee.org/document/9259802
* FairFace paper: https://openaccess.thecvf.com/content/WACV2021/papers/Karkkainen_FairFace_Face_Attribute_Dataset_for_Balanced_Race_Gender_and_Age_WACV_2021_paper.pdf
* UTKFace: https://susanqq.github.io/UTKFace
* RFW (Wang et al. 2019): https://arxiv.org/abs/1812.00194
* Gender Shades: https://proceedings.mlr.press/v81/buolamwini18a.html
* LAION-5B demographic study: https://arxiv.org/abs/2606.23204
* Diverse Diffusion: https://arxiv.org/abs/2310.12583
* Lookism / DeepFace on Stable Diffusion faces: https://arxiv.org/abs/2601.11651
* Reliable demographic inference: https://arxiv.org/abs/2510.20482
* T2I bias survey: https://arxiv.org/abs/2404.01030
* FGSM: https://arxiv.org/abs/1412.6572
* Fairness book: https://fairmlbook.org
