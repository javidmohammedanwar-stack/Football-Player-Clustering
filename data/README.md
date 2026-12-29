# Data sourcing and attribution

This independent implementation uses real match-event observations, not the EA video-game player ratings. The original research data is available under **Creative Commons Attribution 4.0 International** (CC BY 4.0).

## Primary references

- Pappalardo, L., Cintia, P., Rossi, A. et al. (2019), *A public data set of spatio-temporal match events in soccer competitions*, Scientific Data 6, 236. https://doi.org/10.1038/s41597-019-0247-7
- Dataset creators: Luca Pappalardo and Emanuele Massucco / Wyscout. Events: https://figshare.com/articles/dataset/Events/7770599
- Players: https://figshare.com/articles/dataset/Players/7765196
- License: https://creativecommons.org/licenses/by/4.0/

The primary Figshare download returned HTTP 403 in the review environment. For the reference run, the two original-named JSON files were obtained from the attributed teaching mirror by Nathan Michalewicz:
https://github.com/nkmwicz/worldcup2018data

Pinned source files (commit c26d762890137278af61b9b7bfa891a94984141c):

- [events_World_Cup.json](https://github.com/nkmwicz/worldcup2018data/blob/c26d762890137278af61b9b7bfa891a94984141c/events_World_Cup.json)
- [players.json](https://github.com/nkmwicz/worldcup2018data/blob/c26d762890137278af61b9b7bfa891a94984141c/players.json)

Open the file pages and use GitHub's Download raw file control; save both under data/. Prefer the primary Figshare release when accessible. No mirror code, notebooks or derived datasets were copied.

| File | SHA-256 of evaluated mirror file |
|---|---|
| events_World_Cup.json | d789b7cd80671a0dd1263150e997d1450e1ed22cddc8beb7bb2a6266b374a869 |
| players.json | 877a111cb1005b73df5645e9338bd74fb4b496bace2fbc545a72abb3b73efa2e |

The downloaded event file has 101,759 unique events, 64 matches and 32 teams, consistent with published study totals. All event-player IDs map to unique player metadata. The study describes 736 roster players; the observed 602 event-player IDs are not the same denominator. Direct byte identity with Figshare could not be established. Hashes identify the exact reference inputs, not an upstream-authenticated checksum.

## Changes and permissions

The implementation filters shootouts and low-sample players, aggregates event-level actions into player-level numerical features, standardizes training profiles and clusters them. Only aggregate cluster statistics, cohort counts and a derived chart are included. No individual identities, raw records, photos, logos, game ratings or serialized models are distributed.

Attribution for results/metrics.json and docs/benchmark.png: adapted from Pappalardo and Massucco / Wyscout, linked above, under CC BY 4.0. These aggregate derivative assets are offered under CC BY 4.0 subject to attribution; the separate MIT license applies only to independently written code and original documentation, not upstream data or data-derived assets. No affiliation or endorsement is implied.
