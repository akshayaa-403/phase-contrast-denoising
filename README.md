# CardioMotion

[![CI](https://github.com/akshayaa-403/pulse-map/actions/workflows/ci.yml/badge.svg)](https://github.com/akshayaa-403/pulse-map/actions/workflows/ci.yml)

**A tool that watches videos of human heart cells beating in a dish and measures how fast and how hard they squeeze, so a drug that weakens contraction can be seen in human cells before animal or human testing.**

**Interactive results:** [akshayaa-403.github.io/pulse-map](https://akshayaa-403.github.io/pulse-map/) (or open [`site/index.html`](site/index.html) locally)

## Result

Predictions and every analysis setting were frozen (SHA-256 fingerprint, timestamp) **before any drug movie was downloaded**, then tested on 130 public movies of engineered heart tissue from human induced pluripotent stem cells (hiPSC-cardiomyocytes), each drug compared tissue-by-tissue with its own baseline.

| Drug | Prediction | Tissues | Change (95% CI) | Verdict |
|---|---|---|---|---|
| Mavacamten (cardiac myosin inhibitor) | contraction amplitude down | 20 | **−65%** (−71% to −59%) | ✅ confirmed, 20 of 20 tissues |
| Mavacamten | contraction velocity down | 20 | −64% (−67% to −60%) | ✅ confirmed |
| Isoproterenol (β-adrenergic agonist) | beat rate up | 20 | +3% (−14% to +19%) | not detected |
| Endothelin-1 | none (exploratory) | 24–25 | rate +66%, amplitude −8% | exploratory |

Mavacamten binds cardiac myosin and keeps its heads from cycling on actin, so the tissue squeezes less hard: amplitude fell in every one of the 20 tissues. (Its beat rate was not a prediction; it rose a little, median 23 → 28 bpm, untested.) The isoproterenol miss has an identified cause (below) and is reported as a miss.

On **108 synthetic videos with known truth**, each measured by both methods, the classical method (Farnebäck) found every beat, with a median amplitude error of 5% and a contraction-duration error of 4 ms. The learned method (RAFT-small) also found every beat, but its amplitude error was 45%.

## How it works

1. **Resting frames.** Heart cells beat, then rest; the frames where the picture changes least (over a 0.2 s window) are the relaxed state.
2. **Optical flow.** Each frame is compared with the most recent resting frame: dense optical flow gives how far every pixel moved. The per-frame median motion is subtracted, because stage drift moves everything together while contraction is local.
3. **Trace.** The mean remaining displacement per frame, minus a slow rolling-minimum baseline, is the contraction trace.
4. **Beats.** Peaks of the trace are beats. Their timing gives rate and rhythm (inter-beat intervals); their shape gives amplitude, contraction duration, time to peak, 90% relaxation time and peak contraction/relaxation velocity.
5. **Statistics.** The unit is the independent tissue, not the movie. Effects are paired log ratios (drug ÷ same tissue's baseline) averaged over tissues with a 95% bootstrap CI; a prediction is confirmed only if the whole CI lies on the predicted side.

## Repository

```
cardiomotion/          the package: video reading, optical flow, trace + beats, synthetic videos, statistics, CLI
notebooks/             cardiomotion.ipynb: the full Colab run (downloads, freeze, drug study, write-up)
results/               everything the run produced, committed unchanged (see results/README.md)
site/                  the interactive results page (static; data.js is built from results/)
scripts/               build_site_data.py: results/ -> site/data.js
tests/                 settings match the freeze; package == notebook; drug table reproduces; pipeline accuracy
docs/VOTE.md           the design review that scoped the project (biotech, research, regulatory, engineering, lay reader)
```

The notebook is the record of what ran. The package is the same code split into modules, and `tests/test_matches_notebook.py` executes the notebook's own function cells to check the two give identical numbers.

## Use it

```bash
pip install -e ".[formats,video]"     # add [raft] for the learned flow method (PyTorch)
cardiomotion analyze my_video.avi --fps 30 --arrows arrows.mp4
cardiomotion effects results/drug_movies.csv results/prereg/preregistration.json   # reproduces the table above
pytest                                # no datasets or GPU needed
python scripts/build_site_data.py     # rebuild site/data.js after changing results/
```

To rerun the study, open `notebooks/cardiomotion.ipynb` in Google Colab. It downloads the public data itself and checks every file against its checksum. The drug step refuses to run if the analysis settings differ from the frozen ones.

## Limits

- **Scope.** This builds and checks an open analysis tool for video motion of human stem-cell-derived heart cells, a readout that ICH S7B Q&A 2.3 lists as one supporting in vitro platform. It is not a CiPA endpoint, not a qualified proarrhythmia model, and does not predict drug safety in people.
- **Isoproterenol not detected.** These tissues beat only about 5 times in 20 s. In a few baseline movies, irregular beating or a double-counted peak inflates the rate; one baseline reads 82 bpm against 26 bpm after the drug. Those pairs cancel out an increase seen in 15 of 20 tissues. A median-based analysis would show it, but choosing that after seeing the data is not allowed, so the frozen verdict stands.
- **No absolute motion floor.** Beats are peaks that are large *relative to the recording's own trace*, so a recording with no beating still yields tiny "beats". Their amplitude is hundreds of times smaller than a real contraction, which gives them away (see `tests/test_pipeline.py::test_still_video_known_limitation`). A future `analysis_v2` should add an absolute floor.
- **The irregular-rhythm flag over-fires.** It is wrong on slowly beating tissue and on about 1 in 4 regular synthetic videos, so it is not reported as a result.
- **No positive-control arrhythmia videos.** No public videos of drugs such as E-4031, dofetilide or nifedipine were available, so arrhythmia detection is tested only on synthetic rhythms.
- **Modality and resolution.** The drug movies are fluorescence (sarcomere GFP), and the brightfield evidence is a single recording. Frames were downscaled from 450×1900 to 121×512, which may blur sarcomere detail.
- **One disclosed correction after the freeze.** The dataset's pair ids restart in each experiment, so pairs are identified by experiment + pair id. Settings and predictions did not change.

## Data and credits

- **SarcGraph-2DMB.** Mohammadzadeh, Lejeune et al. Harvard Dataverse, [doi:10.7910/DVN/GHMKWJ](https://doi.org/10.7910/DVN/GHMKWJ), CC BY 4.0. The drug movies.
- **Finsberg et al. (2024)**, *Automatic motion estimation with applications to hiPSC-CMs*. [Zenodo 13929568](https://zenodo.org/records/13929568), CC BY 4.0. The brightfield recording.
- **Methods.** Farnebäck (2003) optical flow via OpenCV. RAFT (Teed & Deng, ECCV 2020) via torchvision pretrained weights.

The videos are not redistributed here; only the numbers measured from them are. Code: MIT licence.
