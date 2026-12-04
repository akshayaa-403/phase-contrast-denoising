# CardioMotion results

I built a tool that watches videos of human heart cells beating in a dish and measures how fast and how hard they squeeze, so you can see whether a drug weakens the heart, in human cells, before animal or human testing.

**I wrote down what I expected before I looked**: settings and predictions were frozen in `preregistration.json` before any drug movie was downloaded.

## 1. Accuracy on synthetic videos with known truth

| method    |   videos |   beat_f1 |   rate_error_pct |   amplitude_error_pct |   cd_error_ms |   ttp_error_ms |   ms_per_frame |   irregular_sensitivity |   irregular_specificity |
|:----------|---------:|----------:|-----------------:|----------------------:|--------------:|---------------:|---------------:|------------------------:|------------------------:|
| farneback |      108 |         1 |            0     |                 5.036 |         3.947 |         13.911 |         14.802 |                   0.963 |                   0.741 |
| raft      |      108 |         1 |            0.309 |                45.151 |        49.424 |          9.175 |          9.053 |                   0.963 |                   0.704 |

## 2. Real brightfield video (Finsberg et al.): Farnebäck vs RAFT (agreement, not accuracy)

| method    |   n_beats |   beat_rate_bpm |   contraction_duration_s |   time_to_peak_s |   ms_per_frame |
|:----------|----------:|----------------:|-------------------------:|-----------------:|---------------:|
| farneback |         6 |           59.99 |                   0.4693 |           0.1985 |        17.2482 |

## 3. Real drug effects vs frozen predictions (SarcGraph fluorescence movies)

| drug          | role        | metric                    | predicted   | design   |   n_pairs |   log_ratio |   ci_low |   ci_high |   fold_change | verdict      |
|:--------------|:------------|:--------------------------|:------------|:---------|----------:|------------:|---------:|----------:|--------------:|:-------------|
| isoproterenol | primary     | beat_rate_bpm             | up          | paired   |        20 |       0.032 |   -0.146 |     0.177 |         1.033 | not detected |
| mavacamten    | primary     | amplitude                 | down        | paired   |        20 |      -1.059 |   -1.239 |    -0.886 |         0.347 | confirmed    |
| mavacamten    | secondary   | peak_contraction_velocity | down        | paired   |        20 |      -1.014 |   -1.114 |    -0.919 |         0.363 | confirmed    |
| endothelin-1  | exploratory | beat_rate_bpm             | -           | paired   |        24 |       0.506 |    0.316 |     0.694 |         1.659 | exploratory  |
| endothelin-1  | exploratory | amplitude                 | -           | paired   |        25 |      -0.078 |   -0.151 |    -0.012 |         0.925 | exploratory  |

## Scope

This project builds and checks an open analysis tool for video motion of human stem-cell-derived heart cells, a readout that ICH S7B Q&A 2.3 lists as one supporting in vitro platform; it is not a CiPA endpoint, not a qualified proarrhythmia model, and does not predict drug safety in people.

## Known gaps

- No public videos of positive-control or proarrhythmic drugs (e.g. E-4031, dofetilide, nifedipine) were available, so proarrhythmia detection is tested only on synthetic irregular rhythms.
- The drug movies are fluorescence (sarcomere GFP), not brightfield; the brightfield evidence is one recording.
- Statistics count independent biological samples, not movies; small sample counts are reported as exploratory.
- Agreement with other tools (RAFT, MUSCLEMOTION, SarcGraph) is method comparison, not accuracy.
- Correction after the freeze: the dataset's pair ids restart in each experiment, so pairs are identified by experiment + pair id and each drug is compared with its own experiment's baseline. Analysis settings and predictions were not changed.
- The 'irregular rhythm' flag over-fires on slowly beating tissue and wrongly flagged about 1 in 4 regular synthetic recordings, so it is not used as a headline result.
- Beat counting is the weak point on these slowly beating tissues (about 5 beats in 20 s): in a few baseline movies irregular beating or double-counted peaks inflate the beat rate, and these outlier pairs pull the mean of the isoproterenol rate change toward zero even though most pairs speed up. The preregistered verdict stands; a robust (median-based) re-analysis would be post hoc and is not used to change it.