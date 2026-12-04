# Results of the Colab run

Everything here was produced by [`notebooks/pulse-map.ipynb`](../notebooks/pulse-map.ipynb) on Google Colab (2026-12-04) and is committed unchanged. The page ([`index.html`](../index.html)) and the tests are built from these files.

| File | What it is |
|---|---|
| `prereg/preregistration.json` | Settings, predictions and statistics plan, frozen before any drug movie was downloaded (SHA-256 `9c1ca7b1…`) |
| `prereg/preregistration.md` | The same, readable |
| `prereg/download_log.jsonl` | Every file downloaded, with UTC time; shows the drug archives came after the freeze |
| `day1_check.json` | Feasibility check on one baseline movie before anything else was built |
| `synthetic_sweep.csv` | 108 synthetic videos, each measured by both methods: noise × drift × frame rate × rhythm, scored against known truth |
| `synthetic_overall.csv` | Medians of the sweep per method |
| `finsberg_summary.csv` | The brightfield recording (Finsberg et al.) |
| `drug_movies.csv` | One row per drug-study movie (130): every measurement |
| `drug_effects.csv` | The preregistered tests: paired log ratio, 95% bootstrap CI, verdict |
| `dataset/arms.csv` | Which archive belongs to which condition and tissue |
| `dataset/sarcgraph_file_list.csv` | The Dataverse file list (names, sizes, checksums) |
| `figures/` | Figures saved by the notebook |
| `summary.md` | The notebook's own write-up |

Recompute the drug-effect table from the per-movie rows:

```bash
pulse-map effects results/drug_movies.csv results/prereg/preregistration.json
```
