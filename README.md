# lab-11
# Studded Tire Checkpoint – DSP Image Processing Final Project

**Author(s):** Leslie Foncham Mbunda 
**Notebook:** `studded_tire_notebook.ipynb`. It runs top to bottom in Google Colab with all outputs visible. Seed = 42.

## 1. Objective
A roadside camera has to decide whether a passing car has **studded** or **non-studded** tires. We compare three approaches under realistic degradations (motion blur, low light, sensor noise) and recommend one to the city council with evidence:
- a classical image-processing pipeline,
- a pretrained deep-learning classifier (YOLO11n-cls),
- a hybrid of the two.

## 2. Data and folder structure
- 500 images (250 studded `st`, 250 non-studded `nst`). Split: train 350, validation 76, test 74, balanced in every split. Median size 261×261 px.
- **Leakage audit (dHash, distance ≤ 10):**
  - 26 near-duplicate pairs, of which 11 cross splits and 1 has conflicting labels.
  - 5/76 validation and 3/74 test images have a near-copy in another split.
- All parameters were tuned on **validation**. The test set was used only for the final numbers.

```
data/original/     extracted dataset (never modified)
data/blur/         blur_L5, L15, L25, L35 (test)
data/lowlight/     dark_g1.5_s5, dark_g2.5_s15 (test)
data/combined/     L=15, γ=2.0, σ=10 (test)
data/restored/     Wiener / low-light restored test images
data/results.csv   full robustness table
```

## 3. Methods
- **Classical toolbox:** grayscale, CLAHE, Gaussian 5×5, Otsu, Canny, opening and closing.
- **Stud detector:**
  1. Otsu tire mask.
  2. White top-hat.
  3. Adaptive threshold (mean + k·std inside the tire).
  4. Connected components with size, circularity and eccentricity filters.
  - Parameters were chosen by the ROC-AUC of the blob count on validation.
- **Classical classifier:** HOG (64×64, 9 orientations, 8×8 cells, 2×2 blocks) plus 4 blob features → StandardScaler → RBF-SVM. C was chosen on validation.
- **YOLO11n-cls:** used as provided, not retrained. Inference on CPU.
- **Degradations:**
  - horizontal 1×L box blur, L ∈ {5, 15, 25, 35};
  - gamma darkening (γ = 1.5 or 2.5) plus Gaussian noise (σ = 5 or 15);
  - combined (L = 15, γ = 2.0, σ = 10).
  - Each image gets its own fixed seed.
- **Restoration:**
  - our own FFT Wiener filter, W = H\*/(|H|² + K), with K tuned on validation (K = 3·10⁻³);
  - inverse gamma plus bilateral denoising, with optional CLAHE;
  - for the combined condition we also test the **reverse-order** restoration (inverse gamma + denoise → Wiener), with its own K tuned on validation.
- **Statistics:** accuracy, precision, recall and F1 with "studded" as the positive class; bootstrap 95% CI (1000 resamples); paired bootstrap for differences.

## 4. Results

**Baselines (test, original images)**

| System | Accuracy [95% CI] | Precision | Recall | F1 | ms / image (Colab CPU) |
|---|---|---|---|---|---|
| Classical HOG + blobs + SVM | 0.676 [0.554, 0.784] | 0.633 | 0.838 | 0.721 | 8.8 |
| YOLO11n-cls | **0.905 [0.838, 0.960]** | 0.841 | **1.000** | 0.914 | 19.3 |

All 7 YOLO errors are **false positives** (non-studded tires predicted as studded).

**Image quality of the degradations (test, mean)**

| Condition | L5 | L15 | L25 | L35 | dark γ1.5 σ5 | dark γ2.5 σ15 | combined |
|---|---|---|---|---|---|---|---|
| PSNR (dB) | 23.9 | 19.7 | 18.5 | 17.8 | 18.6 | 12.2 | 12.6 |
| SSIM | 0.759 | 0.461 | 0.376 | 0.335 | 0.836 | 0.420 | 0.250 |

The Wiener filter at L = 15 (validation) raised PSNR from 20.06 dB to 25.22 dB.

**YOLO accuracy per condition and preprocessing (test). Studded recall is in brackets.**

| Condition | none | CLAHE | restoration |
|---|---|---|---|
| original | 0.905 (1.00) | 0.878 | – |
| blur L5 | 0.905 | 0.851 | **0.932** |
| blur L15 | 0.703 (0.51) | 0.676 | **0.878** (0.78) |
| blur L25 | 0.595 (0.32) | 0.595 | **0.824** |
| blur L35 | 0.568 (0.27) | 0.595 | **0.811** |
| dark γ1.5 σ5 | 0.865 | 0.851 | 0.824 |
| dark γ2.5 σ15 | 0.770 (prec. 0.685) | **0.878** | 0.824 |
| combined | 0.662 | 0.581 | 0.568 (0.16) |

The classical classifier stays between 0.54 and 0.69 under every condition. The full table, including precision, recall, F1, CIs and the extra `restore_v2` and `restore+clahe` rows, is in `data/results.csv`.

⚠️ *Insert figures (save them from the notebook with `plt.savefig`):*
- `figures/accuracy_vs_blur.png`
- `figures/blob_boxplot.png`
- `figures/wrong_kernel.png`
- `figures/confident_wrong.png`
- `figures/pr_curve.png`

## 5. Memo to the city council

**To:** City Council, Studded-Tire Pilot
**From:** Image-processing engineering team
**Subject:** Recommendation for the automated studded-tire checkpoint

**Recommendation.** We recommend the **hybrid system**: the YOLO11n-cls deep-learning classifier, with classical Wiener deblurring in front of it whenever the vehicle is moving fast. On clean images YOLO is clearly better than a hand-built classical pipeline: 90.5% accuracy (95% CI 84–96%) against 67.6% (55–78%). It also found every studded tire in the test set (recall 100%). The classical classifier is not good enough under any condition we tested and should not be used to make decisions.

**Which error is worse.** A false positive fines an innocent driver. This is a legal and trust problem, so we treat it as the worse error. A missed studded tire only costs some road wear. This matters because all seven YOLO errors on the test set were false positives: 7 of the 44 cars flagged would have been wrongly fined. We therefore set the decision threshold on the validation precision–recall curve so that validation precision is at least 95–98%. ⚠️ *Insert your chosen threshold and its test precision/recall.* The 95% rule gave a threshold of 0.476, but on the test set precision stayed at 84%. With only 38 non-studded validation images, a threshold cannot guarantee a precision level. **Automatic fines are not justified yet.** The system should flag vehicles, and a human should confirm each photo before a fine is issued.

**Where the system stops being reliable.**
- *Blur.* Accuracy is fine up to about 5 px of motion blur (90.5%). At 15 px it drops to 70%, and it falls further at 25 px (60%) and 35 px (57%). Blur mainly makes the system **miss** studs: recall falls to 51% and then 27%. When the blur length is known, Wiener deblurring restores 88% (15 px) and 81% (35 px). Blur length = vehicle speed × exposure time, so the camera can compute it from the speed radar.
- *Low light.* Strong darkness with sensor noise (γ = 2.5, σ = 15) is more dangerous. Accuracy is 77%, but precision falls to 69%, because noise speckles look like studs. That means **more innocent drivers fined**. CLAHE improves this case to 88%.
- *Night-time speeding car.* In the combined case (15 px blur, dark, noisy) accuracy is only 66%. We consider this condition unreliable. Restoring the image in the wrong order made it worse (57%).

The test set has only 74 images, so all figures carry roughly ±7–10 percentage points of uncertainty.

**Edge deployment.** YOLO needed 19.3 ms per image on a Colab CPU, about 50 images per second. A smaller edge board will be several times slower, but even a tenfold slowdown (about 0.2 s) is fast enough for one photo per passing car. Wiener deblurring adds only a few FFTs per image. 

**Next data to collect.**
1. Real night images taken with infrared illumination and short exposure.
2. Real motion-blurred images at known speeds.
3. Wet, snowy, slushy and dirty tires, and worn studs.
4. More non-studded winter tires with stud-like tread, which caused every error here.
5. A larger test set of at least 500 images, split by vehicle so that near-duplicate photos cannot leak between training and test.

## 6. Bonus – challenge pipeline
An adaptive classical pipeline runs before YOLO:
1. estimate the darkening γ and apply the inverse gamma;
2. estimate the noise σ (Immerkær) and apply non-local-means denoising if needed;
3. estimate the blur length blindly from the cepstrum and apply Wiener with the estimated L;
4. optional CLAHE.

All thresholds were calibrated on validation

## 7. Honest notes and limitations
- Validation accuracy of the SVM was identical for every C. C had no effect, so `gamma` should be tuned instead.
- The test set includes 3 images with a near-duplicate in train or val. The notebook reports YOLO accuracy without them.
- Wiener with the *known* kernel is an upper bound. In the field the kernel must be estimated, and a wrong kernel creates ringing artefacts (Part 5).
