# Preregistration (analysis_v1)

Frozen: 2026-12-04T11:55:17.344792 UTC
Settings fingerprint (SHA-256): `9c1ca7b16f2959b50459d8917bfb436dbd10cd80314592b3028f78bbafaf0a59`

## Predictions
- **isoproterenol**: beat_rate_bpm goes up
- **mavacamten**: amplitude goes down
- **endothelin-1**: exploratory, no directional prediction

## Statistics
- unit_of_analysis: independent biological sample (column: pair_id)
- per_sample_value: mean over that sample's movies in a condition
- effect: log(drug / baseline), paired by sample when the sample has both; otherwise unpaired difference of group means of log values
- ci: 95% percentile bootstrap, 10,000 resamples of samples, seed 0
- verdict: confirmed if CI excludes 0 in the predicted direction; contradicted if it excludes 0 the other way; else not detected
- flow_method: farneback (primary); raft reported as a secondary comparison if a GPU is available
- tuning_allowed_on: ['synthetic videos', 'Finsberg brightfield stack', 'the day-1 baseline movie']

## Movies
- baseline: 65 archives
- isoproterenol: 20 archives
- mavacamten: 20 archives
- endothelin-1: 25 archives