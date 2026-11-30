# phaseqc: phase-contrast culture QC

[![CI](https://github.com/akshayaa-403/phase-contrast-denoising/actions/workflows/ci.yml/badge.svg)](https://github.com/akshayaa-403/phase-contrast-denoising/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Every cell-culture lab looks at its flasks under a phase-contrast microscope and
asks the same questions: **is this image any good, how much of the surface is
covered (confluence), how many cells are there, and when will the culture need
splitting?** Today that is mostly answered by eye, and people disagree by about
10 percentage points (Jaccard et al. 2014).

`phaseqc` answers those questions from the images, and tests one specific claim
along the way: **does removing the optical artifacts of phase contrast (the
bright halo, the faded interiors of flat cells, uneven illumination) make
standard, unretrained analysis tools more accurate, especially on a microscope
they were not tuned on?**

It comes in two forms that compute the same thing:

* a **Python package and CLI** for batches of images and for the evaluation, and
* a **browser dashboard** ([`web/`](web/)) that runs entirely on your computer:
  images are never uploaded. A parity test holds the browser code to the Python
  results (identical masks on the test images).

## What we found

Full tables with confidence intervals: [docs/RESULTS.md](docs/RESULTS.md) (also the
dashboard's Evidence tab).

* **Clean-up is not a general fix.** On the microscope family the tools were
  tuned for (LIVECell, 1,564 test images) it changes confluence error by under
  1 percentage point for every tool. On a different microscope (Glioma C6) it
  helps the tools that struggle most (Cellpose 14.8 → 10.9 pp, calibrated local
  contrast 12.4 → 7.1 pp, with Dice overlap rising too) but makes others worse
  (calibrated local contrast 7.1 → 13.6 pp on the second Glioma set).
* **Errors can cancel.** For the simple threshold, clean-up brings the
  confluence number closer to the truth while Dice overlap collapses (0.56 →
  0.17): the right total area, the wrong pixels. Reporting only confluence would
  have called this a win.
* **Calibrating the measurement beat cleaning the image.** Changing one setting
  of the local-contrast tool on the tuning split cut LIVECell test error from
  19.1 to 11.5 pp.
* **Growth rates are robust to counting errors.** Cellpose undercounts dense
  cultures by about 19%, yet doubling time lands within a median 6–8% of the
  reference, because a constant undercount cancels in a rate.
* **Image-quality limits don't transfer between microscopes.** Fixed limits
  learned on LIVECell rejected 41 of 41 good Glioma images. Comparing each frame
  with the rest of its own run rejected none on either microscope and still
  caught most simulated defects, so that is the default.

## Quick start

Python 3.10+.

```bash
pip install -e ".[cellpose,dev]"     # cellpose is optional (counts, strongest baseline)

# Analyse a folder of your own images (pixel size in micrometres per pixel)
phaseqc analyze path/to/images --pixel-size 0.65 --interval-h 4 --out my_results
```

`analyze` writes `images.csv` (per frame: usability flags, confluence of the
cleaned and the raw image, optional `--count` with Cellpose) and `analysis.json`
(including a logistic growth curve and the forecast time to reach `--target`
confluence, default 80%).

Usability flags compare each frame with the rest of the folder (5+ images).
To use fixed limits instead, calibrate them once on known-good images from
your own microscope:

```bash
phaseqc usability-calibrate path/to/good_images --pixel-size 0.65 --out my_thresholds.json
phaseqc analyze path/to/images --pixel-size 0.65 --thresholds my_thresholds.json --out my_results
```

**The browser dashboard**: open the published page, or serve [`web/`](web/)
locally (`python -m http.server -d web 8000`) and open http://localhost:8000.
Choose images or try the bundled samples (`?sample=series`, `?sample=halo`).

## Reproducing the evaluation

Download the datasets as described in [docs/DATA.md](docs/DATA.md) and set
`PHASEQC_DATA` to their folder. Then:

```bash
phaseqc tune                                    # clean-up settings, LIVECell validation only
phaseqc calibrate                               # local-contrast threshold, LIVECell validation only
phaseqc eval --datasets livecell-test glioma-spec-test glioma-gen \
             --methods flatfield dehalo restore --workers 8 --out results/confluence_fast
phaseqc eval --datasets livecell-test glioma-spec-test glioma-gen --segmenters cellpose \
             --methods restore --crop 1 --workers 8 --out results/confluence_cellpose
phaseqc eval --datasets livecell-test glioma-spec-test glioma-gen --segmenters local_contrast_calibrated \
             --methods restore --workers 8 --out results/confluence_calibrated
phaseqc counts --sources A172 A549 L929 --every 3 --out results/counts
phaseqc usability-eval --out results/usability
phaseqc export-web                              # -> web/data/evidence.json and docs/RESULTS.md
```

On a 16-core CPU without a GPU the full set takes about 8 hours, almost all of
it Cellpose. `counts` saves a checkpoint after each cell line, so an
interrupted run resumes; [scripts/run_remaining.ps1](scripts/run_remaining.ps1)
runs counts, usability and calibration detached from the terminal on Windows.

## How it works

1. **Usability checks** ([`usability.py`](phaseqc/usability.py)): sharpness
   (Laplacian energy), illumination unevenness, clipped pixels and dynamic
   range. By default a frame is flagged when it is a clear outlier from the
   rest of its run (robust z-score on log scores); fixed limits calibrated on
   your own good images are the alternative.
2. **One physical scale** ([`scale.py`](phaseqc/scale.py)): every image is
   resampled to 1.243 µm/px, so every filter width means the same micrometres
   on every microscope.
3. **Clean-up** ([`cleanup.py`](phaseqc/cleanup.py)): flat-field illumination
   correction, then *restoration*. Phase contrast acts like a high-pass filter
   on the cell's optical thickness, which is what creates both the halo and the
   faded interiors. Following the imaging model of Yin, Kanade et al. (Med. Image
   Anal. 2012), we recover a non-negative, smooth thickness map by projected,
   Fourier-preconditioned gradient steps and add back exactly what the optics
   removed. Fine detail of the original image is untouched. Two simpler variants
   (illumination only; halo subtraction only) are kept for the ablation.
4. **Measurement** ([`segment.py`](phaseqc/segment.py)): confluence from a
   simple threshold, from PHANTAST-style local contrast (Jaccard et al. 2014,
   with literature settings and with settings calibrated on the tuning split),
   or from Cellpose 3 (`cyto3`); cell counts from Cellpose.
5. **Growth** ([`counts.py`](phaseqc/counts.py)): doubling time from the
   exponential phase; a logistic curve and the time to reach a target confluence.

## Evaluation design

* **Tuning and calibration use LIVECell validation only.** Settings are frozen
  before any test set is scored.
* **Test sets**: LIVECell test (same instrument family) and Glioma C6 (a
  different microscope, raw phase contrast with strong halos), never used for
  choosing settings.
* **Fixed downstream tools**: the same segmenter settings on raw and cleaned
  images, so differences come from the input.
* **Confidence intervals** resample whole wells or images (cluster bootstrap),
  because neighbouring frames of one well are not independent evidence.
* **Two measures of accuracy**: confluence error (what a lab reads off) and
  Dice overlap (whether the right pixels were found). Where they disagree,
  errors are cancelling, and the report says so.
* Counts are checked against an **independent** reference (fluorescent-nuclei
  counts from a separate imaging channel).

## Repository

```
phaseqc/            Python package (io, datasets, scale, cleanup, segment, metrics,
                    usability, counts, analyze, evaluate, tune, experiments, report, cli)
web/                browser dashboard (pipeline.js is the line-by-line port; tests/ hold
                    the parity and TIFF checks)
scripts/            generators for web samples, parity vectors and TIFF fixtures
tests/              unit tests (no datasets needed)
docs/               DATA.md (downloads, licences, pixel sizes), RESULTS.md (generated)
```

## Licence and data

Code: MIT. The datasets keep their own licences (see [docs/DATA.md](docs/DATA.md));
the sample images in `web/samples/` are CC BY-NC 4.0 with attribution in
[web/samples/README.md](web/samples/README.md).

## References

* Edlund C. et al. LIVECell: a large-scale dataset for label-free live cell segmentation. *Nat. Methods* 18, 1038–1045 (2021).
* Malashin R. et al. Glioma C6: a novel dataset for training and benchmarking cell segmentation (2025). Zenodo 10.5281/zenodo.17352019.
* Jaccard N. et al. Automated method for the rapid and precise estimation of adherent cell culture characteristics from phase contrast microscopy images. *Biotechnol. Bioeng.* 111, 504–517 (2014).
* Yin Z., Kanade T., Chen M. Understanding the phase contrast optics to restore artifact-free microscopy images for segmentation. *Med. Image Anal.* 16, 1047–1062 (2012).
* Stringer C., Pachitariu M. Cellpose3: one-click image restoration for improved cellular segmentation. *Nat. Methods* (2025).
* Ker D.F.E. et al. An engineered approach to stem cell culture: automating the decision process for real-time adaptive subculture of stem cells. *PLoS ONE* 6, e27672 (2011).
* Zhang et al. Enhanced stem cell image segmentation by leveraging visual processing mechanisms. *Front. Bioeng. Biotechnol.* (2025).
