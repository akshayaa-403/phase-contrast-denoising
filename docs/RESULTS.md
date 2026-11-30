# Results

Removing phase-contrast artifacts is not a general fix. On the microscope the tools were tuned for, it changes almost nothing. On a different microscope it can help a lot or hurt, depending on the tool. Calibrating the measurement tool did more for accuracy than cleaning the image, and the image-quality check had to compare frames within a run, because fixed limits did not carry over to another microscope.

- Same instrument family (LIVECell test, 1,564 images): clean-up changes confluence error by 0.0 to 0.6 percentage points for every tool. The images are already well corrected and the tools are tuned to them.
- Different microscope (Glioma C6): clean-up helps the tools that struggle most. Cellpose error on the harder set drops from 14.8 to 10.9 pp and calibrated local contrast from 12.4 to 7.1 pp, and Dice overlap rises with it, so the right pixels are being found.
- Clean-up can also hurt. On the other Glioma set, raw Cellpose (3.6 pp) and raw calibrated local contrast (7.1 pp) get worse after clean-up (4.4 and 13.6 pp). For the simple threshold, confluence error improves while Dice falls from 0.52 to 0.36 and from 0.56 to 0.17: the total area gets closer to the truth while the wrong pixels are marked, so the errors cancel. A confluence number alone would have hidden this.
- Calibrating one setting of the local-contrast tool (epsilon 0.06 to 0.03, chosen on LIVECell validation only) cut test error on LIVECell from 19.1 to 11.5 pp, a larger gain than any clean-up gave there.
- Cell counts and growth: Cellpose undercounts dense A172 cultures by about 19% with or without clean-up. Doubling time, the number a lab acts on, still comes out within a median 6 to 8% of the value from the reference counts, because a constant undercount cancels in a growth rate. Clean-up changes count error by less than one percentage point on A172 and A549 and makes L929 slightly worse (12.2% to 14.2%).
- Usability checks: fixed limits learned on LIVECell flagged every good Glioma image (41 of 41). Comparing each frame with the rest of its own run flagged none on either microscope while still catching most simulated defects (on LIVECell: 85 to 100% of defocus, 89 to 96% of lighting gradients, 87 to 93% of wash-out).

## Confluence error (percentage points; 95% cluster-bootstrap CI)

| Dataset | Segmenter | Images (groups) | Raw | Cleaned | Change | Bias raw | Bias cleaned | Dice raw | Dice cleaned |
|---|---|---|---|---|---|---|---|---|---|
| LIVECell test (Incucyte) | Threshold | 1564 (18) | 23.7 [14.7, 33.7] | 23.1 [14.6, 32.6] | **-0.6 [-1.1, -0.1]** | -22.7 [-33.0, -13.1] | -22.1 [-31.9, -13.0] | 0.58 [0.48, 0.67] | 0.59 [0.50, 0.68] |
| LIVECell test (Incucyte) | Local contrast (published settings) | 1564 (18) | 19.1 [11.2, 27.8] | 18.6 [10.7, 27.2] | **-0.6 [-0.7, -0.4]** | -16.5 [-26.2, -7.1] | -15.9 [-25.5, -6.6] | 0.66 [0.58, 0.74] | 0.68 [0.59, 0.75] |
| LIVECell test (Incucyte) | Local contrast (calibrated) | 1564 (18) | 11.5 [7.2, 16.3] | 11.3 [7.1, 15.8] | **-0.3 [-0.5, -0.1]** | -3.9 [-10.8, 2.5] | -3.6 [-10.3, 2.6] | 0.79 [0.75, 0.83] | 0.80 [0.76, 0.84] |
| LIVECell test (Incucyte) (1 crop/frame) | Cellpose cyto3 | 391 (18) | 4.4 [3.2, 6.0] | 4.4 [3.2, 5.9] | **-0.0 [-0.2, 0.2]** | -4.0 [-5.6, -2.7] | -4.0 [-5.6, -2.8] | 0.90 [0.87, 0.92] | 0.90 [0.87, 0.92] |
| Glioma C6 spec test (BestScope) | Threshold | 11 (11) | 9.5 [7.4, 11.7] | 5.4 [3.8, 6.8] | **-4.1 [-6.7, -1.3]** | -7.2 [-11.0, -2.8] | -1.7 [-5.0, 1.9] | 0.52 [0.49, 0.54] | 0.36 [0.33, 0.38] |
| Glioma C6 spec test (BestScope) | Local contrast (published settings) | 11 (11) | 20.7 [18.5, 22.9] | 18.0 [16.2, 20.0] | **-2.6 [-3.6, -1.9]** | -20.7 [-22.9, -18.5] | -18.0 [-20.0, -16.2] | 0.15 [0.12, 0.19] | 0.32 [0.26, 0.37] |
| Glioma C6 spec test (BestScope) | Local contrast (calibrated) | 11 (11) | 12.4 [10.8, 14.1] | 7.1 [5.6, 8.6] | **-5.4 [-6.6, -4.4]** | -12.4 [-14.1, -10.8] | -7.1 [-8.6, -5.6] | 0.53 [0.50, 0.56] | 0.68 [0.67, 0.70] |
| Glioma C6 spec test (BestScope) | Cellpose cyto3 | 11 (11) | 14.8 [12.5, 17.4] | 10.9 [8.2, 14.0] | **-3.9 [-4.9, -2.8]** | -14.8 [-17.4, -12.5] | -10.9 [-14.0, -8.2] | 0.51 [0.47, 0.55] | 0.54 [0.51, 0.58] |
| Glioma C6 gen (BestScope) | Threshold | 30 (30) | 12.9 [9.2, 16.8] | 6.3 [4.8, 7.8] | **-6.6 [-9.7, -3.7]** | 12.9 [9.2, 16.7] | 4.1 [1.8, 6.4] | 0.56 [0.50, 0.62] | 0.17 [0.15, 0.20] |
| Glioma C6 gen (BestScope) | Local contrast (published settings) | 30 (30) | 8.2 [7.1, 9.3] | 5.0 [3.7, 6.3] | **-3.3 [-4.3, -2.2]** | -8.2 [-9.3, -7.1] | -4.4 [-6.0, -2.9] | 0.48 [0.40, 0.56] | 0.53 [0.45, 0.61] |
| Glioma C6 gen (BestScope) | Local contrast (calibrated) | 30 (30) | 7.1 [5.9, 8.4] | 13.6 [10.1, 17.0] | **6.5 [3.9, 9.2]** | 4.9 [2.7, 7.1] | 12.8 [9.0, 16.6] | 0.73 [0.71, 0.75] | 0.67 [0.65, 0.69] |
| Glioma C6 gen (BestScope) | Cellpose cyto3 | 30 (30) | 3.6 [2.8, 4.4] | 4.4 [3.6, 5.2] | **0.8 [0.3, 1.3]** | -3.4 [-4.2, -2.5] | -4.4 [-5.2, -3.5] | 0.76 [0.72, 0.80] | 0.72 [0.67, 0.76] |

## Ablation: change in error vs raw (pp)

| Dataset | Segmenter | Illumination only | Halo only | Restore |
|---|---|---|---|---|
| Glioma C6 gen (BestScope) | Local contrast (published settings) | -0.0 [-0.0, 0.0] | 5.3 [4.1, 6.4] | -3.3 [-4.3, -2.2] |
| Glioma C6 gen (BestScope) | Threshold | -9.1 [-13.6, -4.9] | -10.4 [-14.8, -6.3] | -6.6 [-9.7, -3.7] |
| Glioma C6 spec test (BestScope) | Local contrast (published settings) | 0.0 [-0.0, 0.0] | 1.1 [0.9, 1.4] | -2.6 [-3.6, -1.9] |
| Glioma C6 spec test (BestScope) | Threshold | 0.8 [-0.3, 2.3] | 3.6 [2.1, 5.7] | -4.1 [-6.7, -1.3] |
| LIVECell test (Incucyte) | Local contrast (published settings) | 0.0 [-0.0, 0.0] | 2.0 [1.2, 2.7] | -0.6 [-0.7, -0.4] |
| LIVECell test (Incucyte) | Threshold | 0.0 [-0.0, 0.0] | 0.1 [-0.1, 0.3] | -0.6 [-1.1, -0.1] |

## Cell counts (Cellpose cyto3)

| Dataset | Images (groups) | Mean ref. | Abs % error raw | Abs % error cleaned | Bias % raw | Bias % cleaned |
|---|---|---|---|---|---|---|
| A172 (LIVECell counts) | 120 (12) | 1234 | 19.3 [15.7, 23.1] | 19.0 [15.4, 22.7] | -19.1 [-23.0, -15.4] | -18.7 [-22.4, -15.2] |
| A549 (LIVECell counts) | 148 (15) | 1024 | 13.2 [10.9, 15.6] | 12.4 [10.4, 14.6] | 1.8 [-1.5, 5.2] | 2.3 [-0.6, 4.9] |
| L929 test (other microscope) | 63 (24) | 45 | 12.2 [6.9, 20.5] | 14.2 [9.6, 20.4] | 9.1 [3.7, 17.7] | -4.6 [-10.9, 3.3] |

## Doubling time from counts

| Dataset | Wells | Median abs error raw | Median abs error cleaned |
|---|---|---|---|
| A172 (LIVECell counts) | 12 | 8.2% | 6.7% |
| A549 (LIVECell counts) | 15 | 6.4% | 6.0% |

## Usability checks (simulated defects): % of images flagged

Fixed thresholds calibrated on 570 LIVECell validation images. Tested on 54 LIVECell test and 41 Glioma C6 images with simulated defects.

| Defect | Severity | LIVECell, fixed | LIVECell, batch | Glioma, fixed | Glioma, batch |
|---|---|---|---|---|---|
| none | 0 | 4% | 0% | 100% | 0% |
| defocus | 1.5 | 94% | 85% | 100% | 51% |
| defocus | 3.0 | 100% | 98% | 100% | 100% |
| defocus | 6.0 | 100% | 100% | 100% | 100% |
| illumination_gradient | 0.1 | 100% | 89% | 100% | 51% |
| illumination_gradient | 0.2 | 100% | 89% | 100% | 68% |
| illumination_gradient | 0.4 | 100% | 96% | 100% | 100% |
| overexpose | 1.5 | 30% | 26% | 100% | 100% |
| overexpose | 2.0 | 100% | 100% | 100% | 100% |
| overexpose | 3.0 | 100% | 100% | 100% | 100% |
| wash_out | 0.05 | 100% | 93% | 100% | 100% |
| wash_out | 0.15 | 96% | 89% | 100% | 100% |
| wash_out | 0.3 | 70% | 87% | 100% | 100% |

## Tuning (LIVECell validation only)

Raw mean |error| 13.79 pp; best restore setting {'halo_um': 6.0, 'smoothness': 0.01, 'ridge': 0.001, 'mean_abs_error_pp': 13.429491732226106} .

## Limitations

- The usability checks are tested only on simulated defects; no public dataset of real labelled bad frames was found. The batch comparison assumes most frames of a run are good; a defect that affects every frame (for example a dirty condenser all day) will not stand out. Labs can use fixed limits calibrated on their own good images instead (phaseqc usability-calibrate).
- The batch rule was first written on raw scores; testing showed that a wash-out could never be flagged in a varied batch because the scores cannot drop below zero. It was changed to log scores and re-tested on the same simulated defects, so those usability numbers are not fully held out.
- The Glioma C6 pixel size (0.44 µm/px at 10x) is an estimate from the camera format, cross-checked against cell sizes; it is not published.
- For the threshold tool on Glioma, a fix that limits restoration to cell regions was tried on the separate Glioma training split and did not help, so it was not adopted. The failure is reported as is.
- Cellpose on LIVECell test was run on one crop per frame (391 images) to bound CPU time; the fast tools used all 1,564.
- Counts and growth curves use every third time point of each well. L929 has single images, so no growth curve.
- EVICAN was downloaded but not used: its images were resized by the authors, so the per-image scale needed for micrometre-based settings is unknown.
- All results are from CPU runs of fixed, unretrained tools. Retraining a segmenter on a lab's own images may make clean-up unnecessary.
