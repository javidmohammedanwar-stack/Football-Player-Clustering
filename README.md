# Football Player Style Clustering — 2018 World Cup

**An independent sports analytics portfolio project by Mohammed Anwar Javid.**

Explore how recorded match actions distinguish broad outfield playing styles using unsupervised learning. This is a real football event-data study, not a model of EA SPORTS FIFA game ratings, a player valuation system or a reproduction of an internship assignment.

![Benchmark: training silhouette and stability across k=2–6; standardized feature profiles of two clusters](docs/benchmark.png)

## Problem and approach

Scouts and analysts can use exploratory groupings to identify broadly comparable activity profiles before further video and contextual analysis. K-means summarizes event-based similarities; it cannot determine a player's overall ability, position or market value.

| Evidence | Result |
|---|---:|
| Recorded events | 101,759 |
| Matches / national teams | 64 / 32 |
| Distinct event-player IDs | 602 |
| Eligible outfield players | 381 |
| Train / holdout players | 304 / 77 |
| Selected clusters | 2 |
| Training silhouette | 0.309 |
| Holdout silhouette | 0.300 |
| Mean resampling ARI | 0.995 |
| Holdout Davies–Bouldin index | 1.233 |

The best training silhouette across k=2–6 selected two groups, with minimum cluster support of ten training players. Separation is modest despite strong agreement under the specified resampling test. There are no ground-truth style labels; these are **not accuracy scores**.

## What the groups suggest

Means across all assigned eligible players (training and holdout); event proportions are not per 90 minutes.

| Feature | C1: deeper, passing-oriented | C2: advanced, duel/shot-oriented |
|---|---:|---:|
| Players | 256 | 125 |
| Pass share | 60.0% | 42.9% |
| Duel share | 22.7% | 38.2% |
| Shot share | 0.83% | 3.01% |
| Mean action start x (0–100) | 44.7 | 62.3 |
| Forward pass share | 47.2% | 31.8% |
| Tagged pass accuracy | 86.3% | 77.3% |

These labels describe observed group averages only. Both contain midfielders. Team tactics, opposition and opportunities can materially affect all features.

## Architecture

```mermaid
flowchart LR
 A[Licensed event and metadata JSON] --> B[Validate release and join player roles]
 B --> C[Filter and aggregate actions]
 C --> D[Player-level train and holdout split]
 D --> E[Fit training scaler and K-means candidates]
 E --> F[Select k and test held-out players]
 F --> G[Aggregate metrics and benchmark chart]
```

**Stack:** Python 3.12, pandas, NumPy, scikit-learn, Matplotlib, unittest and GitHub Actions.

## Reproduce locally

Clone or download this repository, open a terminal in its root, and use Python 3.12.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.cluster --synthetic --out /tmp/football_synthetic.json
```

The test and synthetic paths do not download any data. Use a writable alternative path to /tmp on Windows.

For real evaluation, obtain the two source JSON files as described in [data access and attribution](data/README.md). Place them in the ignored data directory. For the reference Linux run, use:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m src.cluster \
  --events data/events_World_Cup.json --players data/players.json \
  --out results/metrics.json --plot docs/benchmark.png
```

On Windows set those environment variables to 1 using PowerShell, then run the same Python command on one line. Compare source hashes with the data guide. Exact output bytes were checked within one environment; library/platform changes may alter floating-point rounding or plot rendering.

## Documentation

- [Data access, citation and licenses](data/README.md)
- [Methodology, limitations and candidate comparison](docs/METHODOLOGY.md)
- [Testing and reproduction evidence](docs/TEST_EVIDENCE.md)
- [Learning guide](docs/LEARNING_GUIDE.md)
- [Machine-readable aggregate results](results/metrics.json)

## Responsible interpretation and future work

- One tournament, no minutes played or off-ball tracking; excludes goalkeepers and low-activity players.
- Features partly overlap and reflect position and team tactics. Accuracy tags are event descriptions, not overall skill.
- Player holdout shares matches/teams with training; it is not a future-season validation.
- Explore compositional features, hierarchical clustering, per-90 normalization with licensed minutes, team-level holdouts and further tournaments.
- Do not use these groups alone for selection, recruitment, compensation or performance judgments.

Source and benchmark attribution is to Pappalardo & Massucco / Wyscout under CC BY 4.0. Data and aggregate derivative assets are separate from the MIT implementation license. Raw files and trained models are not included.
