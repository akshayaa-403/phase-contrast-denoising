# Data

No dataset is stored in this repository. Download the files below yourself from
the official sources, check them, and point `phaseqc` at the folder with the
`PHASEQC_DATA` environment variable (default: `~/data/phase-contrast`).

## Layout

```
<PHASEQC_DATA>/
├── _downloads/                      original archives (keep, for re-checking hashes)
├── livecell/
│   ├── images/livecell_test_images/, livecell_train_val_images/
│   └── annotations/livecell_coco_val.json, livecell_coco_test.json
├── A172/, A549/                     LIVECell nuclear-count benchmark images
├── A172_counts.json, A549_counts.json
├── glioma_c6/dataset/{spec,gen}/…   Glioma C6
├── doi-10.17617-3.ajbv1s/           EVICAN (downloaded but not used for results; see below)
├── L929-PhC_Dataset/                L929-PhC (counts only)
└── CHECKSUMS.txt                    SHA-256 of everything in _downloads
```

## Files, sources and checks

| Dataset | File | Official URL | Size (bytes) | Check |
|---|---|---|---|---|
| LIVECell | images.zip | https://livecell-dataset.s3.eu-central-1.amazonaws.com/LIVECell_dataset_2021/images.zip | 1,241,715,651 | size (no published hash) |
| LIVECell | livecell_coco_val.json | …/LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_val.json | 97,272,542 | size |
| LIVECell | livecell_coco_test.json | …/LIVECell_dataset_2021/annotations/LIVECell/livecell_coco_test.json | 260,794,837 | size |
| LIVECell counts | A172.zip, A549.zip | …/LIVECell_dataset_2021/nuclear_count_benchmark/ | 331,090,985 / 379,110,094 | size |
| LIVECell counts | A172_counts.json, A549_counts.json | same folder | 10,973 / 14,064 | MD5 9446d489389e213c78f5dad87276afec / 0c0797ebd3040c826af5891605f8d1d7 |
| Glioma C6 | dataset.zip | https://zenodo.org/records/17352019/files/dataset.zip | 946,995,105 | MD5 1a349451b03982c6cb4d6fcfda52d90d |
| L929-PhC | L929-PhC_Dataset.zip | https://zenodo.org/records/23103970/files/L929-PhC_Dataset.zip | 94,042,553 | MD5 6cbcbcf6de0520cc728b2457c4516ca0 |
| EVICAN | EVICAN_eval2019.zip + 3 × instances_eval2019_*_EVICAN2.json | https://doi.org/10.17617/3.AJBV1S | 7,665,604 | MD5 fc51f3a2b3e644e8fc38b55f698e0b16 |

`…` = `https://livecell-dataset.s3.eu-central-1.amazonaws.com`

Download with `curl.exe -L --fail --proto "=https" --retry 5 -C - -o <file> <url>`
(HTTPS only, resumable), check size and MD5, list each archive before extracting
(no absolute paths, no `..`), extract with `tar -xf` into its own folder, and
record SHA-256 hashes.

## Licences

| Dataset | Licence | What it allows here |
|---|---|---|
| LIVECell | CC BY-NC 4.0 (Figshare lists CC BY 4.0 but holds no files; the stricter one is followed) | Non-commercial use and redistribution with attribution. Ten converted frames ship as dashboard samples. |
| Glioma C6 | CC BY-NC 4.0 | Same; one downscaled frame ships as a sample. |
| L929-PhC | CC BY-NC 4.0 (bundled licence.txt; Zenodo lists CC BY 4.0) | Used for evaluation only. |
| EVICAN | Repository page: CC BY 4.0; annotation files: CC BY-NC-SA 2.0 | Not used for results. |
| Cell Tracking Challenge | Custom terms: public non-challenge use needs the organisers' permission | Not used. |

## Pixel sizes

Every setting is in micrometres, so each dataset needs a pixel size.

| Dataset | µm/px | Source |
|---|---|---|
| LIVECell, LIVECell counts | 1.243 | 1.75 mm field over 1408 px (Edlund et al. 2021) |
| Glioma C6, 10x | 0.44 | **Estimate.** 2592×1944 camera (2.2 µm sensor pixels typical for this format) behind an assumed 0.5x adapter. Independently, matching the median annotated C6 cell area to LIVECell's glioma line A172 gives about 0.50 µm/px. |
| Glioma C6, 20x | 0.22 | Half the 10x estimate. |
| L929-PhC (20x) | 0.5 | **Assumption.** Not published. Counting uses Cellpose's automatic cell-size estimate, which reduces sensitivity to this. |
| EVICAN | 0.5 | Rough; images were resized by the authors, so per-image scale is unknown. |

## What is used for what

| Role | Data |
|---|---|
| Choosing clean-up settings and calibrating segmenters | LIVECell validation (570 images) only |
| Held-out confluence test, same microscope family | LIVECell test (1,564 images, 18 well positions) |
| Held-out confluence test, different microscope, raw phase contrast | Glioma C6 spec test (11) and gen (30) |
| Development of a post-hoc fix (after seeing test results) | Glioma C6 spec train (30) |
| Cell counts and doubling time | LIVECell A172 / A549 nuclear-count benchmark (fluorescent-nuclei counts), L929-PhC test (boxed cells, other microscope) |
| Usability thresholds | Calibrated on LIVECell validation; tested on LIVECell test with simulated defects |

## Exclusions, decided on data quality, not results

* **EVICAN** evaluation set: modality is not labelled per image (many images look
  like relief or bright-field contrast rather than phase contrast), images are
  small crops (~5 cells), resized by the authors (unknown scale) and JPEG-compressed.
  An 8-image smoke test ran on it before this decision; no EVICAN result is reported.
* **A549 count benchmark**: images whose published reference count is missing (NaN)
  are skipped.
* **Cell Tracking Challenge** (PhC-C2DH-U373, PhC-C2DL-PSC): licence terms.
