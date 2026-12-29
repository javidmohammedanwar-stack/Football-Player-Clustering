# Methodology and interpretation

Reference input: 2018 men's World Cup events and player-role codes. The metadata contains other competitions' players, but the cohort consists only of player IDs appearing in the tournament event file.

## Cohort and features

101,759 unique events across 64 matches and 32 teams; 602 event players (196 DF, 226 MD, 139 FW, 41 GK). Remove 76 shootout events. Restrict to outfield roles; 561 outfield IDs remain before eligibility checks. Require at least 80 recorded actions in at least two matches, valid event start x on at least 95% of actions, and at least ten usable pass directions and ten unambiguous pass accuracy tags. 180 players fail the event/match threshold, yielding 381 profiles. Two pass events lack usable end coordinates and two lack an unambiguous accuracy tag, counted across pre-threshold outfield records; omit them from the relevant denominator. No invalid start x was observed.

Event type IDs (Wyscout taxonomy): pass 8, duel 1, shot 10, free kick category 3 (restart), other on-ball 7. Divide each count by total recorded actions, including other event types, and multiply by 100. Mean starting x uses available valid coordinates on the source's attacking-direction scale of 0–100; forward means pass end x minus start x greater than 5 on that scale. Accuracy uses mutually exclusive tags 1801 (accurate) and 1802 (not accurate). This does not measure expected pass value or successful dribbling.

Eight numerical features only: five event shares plus mean start x, forward pass share, and tagged pass accuracy. No player ID, role, nationality or name is a model feature. Role is used for outfield inclusion and aggregate interpretation only.

## Model selection and validation

Sort by player ID, then randomly split 80/20 with seed 42. Fit StandardScaler on the 304 training players only. Fit KMeans with k=2–6, seed 42, n_init=20; choose highest training silhouette among solutions with at least ten training players per cluster. Use ten 80% subsamples of standardized training profiles; refit K-means on each and compute adjusted Rand index (ARI) against original training assignments. Scaler remains fixed across resamples, so this is conditional stability, not full-pipeline external replication. The 77 held-out player profiles are transformed and assigned using the chosen training fit; report unsupervised metrics there.

| k | Training silhouette | Mean resample ARI | Min train group |
|---:|---:|---:|---:|
| 2 | 0.309 | 0.995 | 96 |
| 3 | 0.254 | 0.942 | 80 |
| 4 | 0.246 | 0.853 | 56 |
| 5 | 0.232 | 0.859 | 32 |
| 6 | 0.199 | 0.739 | 32 |

Selected k=2. Holdout silhouette 0.300, Davies–Bouldin 1.233 (lower is better), Calinski–Harabasz 42.278 (relative comparison only). Silhouette describes cohesion vs separation; ARI describes agreement in assignments independent of label numbers. Their scales and meanings differ. No ground truth, causal claims or prediction accuracy.

Group order is determined by training center mean start x. Chart colors show standardized training centers; text labels indicate full cohort sizes. Across the entire cohort, C1 has 143 defenders, 108 midfielders and 5 forwards; C2 has 2 defenders, 55 midfielders and 68 forwards. This supports a coarse positional/activity interpretation, not definitive tactical roles.

Threshold sensitivity: using the fixed selected scaler/model, minimum 60 actions yields 407 players with group sizes 143/264; minimum 100 yields 357 players, groups 116/241. All common profiles use the same features and fixed fit. This checks cohort size effects, not robustness to refitting.

## Limits

Event proportions are compositional and correlated; equal standardization does not imply equal tactical importance. Some actions are omitted by recording design; no off-ball movement, duration-normalized workload or opponent-strength controls. A single competition gives limited generalizability. The split is by player, not team or match; shared contexts are possible. Future work should compare alternate distance metrics, role-specific clustering, full-pipeline bootstrap and temporal/team-held-out validation.
