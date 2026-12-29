"""Reproducible aggregate player-style clustering. No EA ratings or model export."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
EVENT_COUNT = 101759
MATCH_COUNT = 64
FEATURES = ["pass_share", "duel_share", "shot_share", "restart_share",
            "other_ball_share", "mean_start_x", "forward_pass_share", "pass_accuracy"]
SHARES = dict(pass_share=8, duel_share=1, shot_share=10, restart_share=3, other_ball_share=7)

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def profiles(events, players, *, min_events=80, strict=True):
    """One row per outfield player; percentages of recorded actions, not per 90."""
    roles = {}
    for player in players:
        pid = player["wyId"]
        if pid in roles:
            raise ValueError("duplicate player metadata ID")
        roles[pid] = player["role"]["code2"]
    ids = {e["id"] for e in events}
    if len(ids) != len(events):
        raise ValueError("duplicate event ID")
    match_ids = {e["matchId"] for e in events}
    team_ids = {e["teamId"] for e in events}
    if strict and (len(events) != EVENT_COUNT or len(match_ids) != MATCH_COUNT or len(team_ids) != 32):
        raise ValueError("Not the complete 2018 World Cup event release")
    raw_ids = {e["playerId"] for e in events}
    if not raw_ids <= roles.keys():
        raise ValueError("missing event-player metadata")
    accum = defaultdict(list)
    penalties = 0
    for e in events:
        if e["matchPeriod"] not in {"1H","2H","E1","E2","P"}:
            raise ValueError("unrecognized match period")
        if e["eventId"] not in range(1,11):
            raise ValueError("unrecognized event type")
        if e["matchPeriod"] == "P":
            penalties += 1
            continue
        if roles[e["playerId"]] not in {"DF","MD","FW"}:
            continue
        accum[e["playerId"]].append(e)
    records = []
    excluded = Counter()
    invalid_x = missing_pass_end = unknown_pass_tag = 0
    for pid, rows in sorted(accum.items()):
        n = len(rows)
        counts = Counter(e["eventId"] for e in rows)
        matches = len({e["matchId"] for e in rows})
        starts = []
        pass_direction = []
        accuracy = []
        for e in rows:
            pos = e["positions"]
            x0 = pos[0]["x"] if pos else None
            valid_start = isinstance(x0,(int,float)) and 0 <= x0 <= 100
            if valid_start:
                starts.append(x0)
            else:
                invalid_x += 1
            if e["eventId"] == 8:
                x1 = pos[1]["x"] if len(pos)>1 else None
                if valid_start and isinstance(x1,(int,float)) and 0 <= x1 <= 100:
                    pass_direction.append(x1-x0 > 5)
                else:
                    missing_pass_end += 1
                tags = {t["id"] for t in e["tags"]}
                if (1801 in tags) != (1802 in tags):
                    accuracy.append(1801 in tags)
                else:
                    unknown_pass_tag += 1
        if n < min_events or matches < 2:
            excluded["insufficient_events_or_matches"] += 1
            continue
        if len(starts) < .95*n or len(pass_direction)<10 or len(accuracy)<10:
            excluded["insufficient_valid_coordinates_or_passes"] += 1
            continue
        records.append(dict(player_id=pid, role=roles[pid], events=n, matches=matches,
                    **{k:100*counts[v]/n for k,v in SHARES.items()},
                    mean_start_x=float(np.mean(starts)),
                    forward_pass_share=100*float(np.mean(pass_direction)),
                    pass_accuracy=100*float(np.mean(accuracy))))
    frame = pd.DataFrame(records)
    if len(frame)<1:
        raise ValueError("no eligible outfield profiles")
    flow = dict(raw_events=len(events), matches=len(match_ids), teams=len(team_ids),
                distinct_event_players=len(raw_ids), raw_event_player_roles=dict(sorted(Counter(roles[i] for i in raw_ids).items())),
                shootout_events_excluded=penalties, outfield_players_before_threshold=len(accum),
                retained=len(frame), exclusions=dict(excluded), invalid_start_x=invalid_x,
                passes_without_valid_end=missing_pass_end, passes_without_unambiguous_accuracy_tag=unknown_pass_tag)
    return frame, flow

def fit_model(x,k,seed=SEED):
    return KMeans(n_clusters=k,random_state=seed,n_init=20).fit(x)

def quality(x, labels):
    if len(set(labels))<2 or len(set(labels))==len(labels):
        return {"silhouette":None,"davies_bouldin":None,"calinski_harabasz":None}
    return dict(silhouette=float(silhouette_score(x,labels)),
                davies_bouldin=float(davies_bouldin_score(x,labels)),
                calinski_harabasz=float(calinski_harabasz_score(x,labels)))

def evaluate(frame, *, source):
    if source not in {"synthetic","wyscout_2018_mirror"}:
        raise ValueError("explicit source label required")
    if frame.player_id.duplicated().any() or len(frame)<80:
        raise ValueError("need >=80 unique eligible players")
    frame = frame.sort_values("player_id").reset_index(drop=True)
    if not np.isfinite(frame[FEATURES]).all().all():
        raise ValueError("nonfinite feature")
    # By-player holdout, not independent matches or teams.
    train, test = train_test_split(frame,test_size=.2,random_state=SEED)
    train=train.sort_values("player_id");test=test.sort_values("player_id")
    scaler=StandardScaler().fit(train[FEATURES])
    x=scaler.transform(train[FEATURES]);t=scaler.transform(test[FEATURES])
    candidates={};models={}
    for k in range(2,7):
        model=fit_model(x,k); models[k]=model
        labels=model.labels_
        sizes=np.bincount(labels,minlength=k)
        rng=np.random.default_rng(SEED)
        aris=[]
        for r in range(10):
            idx=np.sort(rng.choice(len(x),size=int(.8*len(x)),replace=False))
            subs=fit_model(x[idx],k,SEED+r+1)
            aris.append(adjusted_rand_score(labels,subs.predict(x)))
        candidates[str(k)]={**quality(x,labels),"min_train_cluster":int(sizes.min()),
             "inertia":float(model.inertia_), "stability_ari_mean":float(np.mean(aris)),
             "stability_ari_min":float(np.min(aris))}
    eligible=[k for k in models if candidates[str(k)]["min_train_cluster"]>=10 and candidates[str(k)]["silhouette"] is not None]
    if not eligible: raise ValueError("no candidate meets minimum cluster support")
    winner=max(eligible,key=lambda k:(candidates[str(k)]["silhouette"],-k))
    model=models[winner]; pred=model.predict(t)
    # Stable, deterministic reporting IDs: order by train center mean start x.
    order=np.argsort(model.cluster_centers_[:,FEATURES.index("mean_start_x")])
    remap={int(old):i+1 for i,old in enumerate(order)}
    allx=scaler.transform(frame[FEATURES]); all_labels=model.predict(allx)
    groups=[]
    for old in order:
        sub=frame.loc[all_labels==old]
        groups.append({"cluster":remap[int(old)],"players":len(sub),
             "train_players":int((model.labels_==old).sum()),"holdout_players":int((pred==old).sum()),
             "feature_means":{k:float(sub[k].mean()) for k in FEATURES},
             "train_center_z":{k:float(model.cluster_centers_[old,j]) for j,k in enumerate(FEATURES)},
             "role_counts":{k:int((sub.role==k).sum()) for k in ("DF","MD","FW")}})
    result=dict(source=source,seed=SEED,features=FEATURES,players=len(frame),train_players=len(train),
                holdout_players=len(test),candidates=candidates,selected_k=winner,
                holdout_quality=quality(t,pred),profiles=groups)
    return result, scaler, model, frame

def synthetic_profiles():
    """Artificial grouped fixture (never real-player evidence)."""
    rng=np.random.default_rng(SEED)
    rows=[]
    for i in range(180):
        style=i%3
        center=np.array([55,20,2,5,10,32,32,84]) + style*np.array([-12,8,4,-1,4,18,6,-9])
        values=np.clip(center+rng.normal(0,1.2,len(FEATURES)),0,100)
        rows.append(dict(player_id=i,role=["DF","MD","FW"][style],events=100,matches=3,**dict(zip(FEATURES,values))))
    return pd.DataFrame(rows)

def plot_report(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    c=result["candidates"]; ks=[int(k) for k in c]; groups=result["profiles"]
    fig, ax=plt.subplots(1,2,figsize=(12,4.7),facecolor="#f4f8fb",gridspec_kw={"width_ratios":[1,1.6]})
    a,b=ax
    a.plot(ks,[c[str(k)]["silhouette"] for k in ks],color="#147c80",marker="o",lw=2,label="Train silhouette")
    a.plot(ks,[c[str(k)]["stability_ari_mean"] for k in ks],color="#bd6d2e",marker="s",lw=2,label="Resample ARI")
    a.axvline(result["selected_k"],color="#526a7c",ls="--",lw=1,label="Selected k")
    a.set(xticks=ks,xlabel="Number of clusters",ylabel="Index (higher is better)",title="Candidate quality & stability")
    a.legend(loc="best",fontsize=8,frameon=False);a.grid(alpha=.2)
    vals=np.array([[g["train_center_z"][f] for f in FEATURES] for g in groups])
    lim=max(1,float(np.max(np.abs(vals))))
    im=b.imshow(vals,aspect="auto",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    labels=["Pass","Duel","Shot","Restart","Other ball","Start x","Forward pass","Pass accuracy"]
    b.set_xticks(range(len(labels)),labels,rotation=48,ha="right")
    b.set_yticks(range(len(groups)),[f'C{g["cluster"]} · {g["players"]} players' for g in groups])
    b.set_title("Training centers (standardized features)")
    for i in range(len(groups)):
        for j,v in enumerate(vals[i]): b.text(j,i,f"{v:+.1f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.65*lim else "#172b3a")
    fig.colorbar(im,ax=b,shrink=.8,label="Standard deviations from train mean")
    fig.suptitle("2018 World Cup | Player-style clustering" if result["source"]!="synthetic" else "Synthetic demonstration | Player-style clustering",x=.07,ha="left",weight="bold",fontsize=15)
    fig.text(.07,.015,"Illustrative groups, not player rankings. Source: Wyscout / Pappalardo & Massucco (CC BY 4.0)." if result["source"]!="synthetic" else "Fictional data; not football evidence.",fontsize=9,color="#526a7c")
    fig.subplots_adjust(left=.085,right=.96,bottom=.26,top=.82,wspace=.46)
    fig.savefig(path,dpi=180,bbox_inches="tight",metadata={"Software":"Independent clustering benchmark"})
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events",type=Path);p.add_argument("--players",type=Path)
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",type=Path,default=Path("results/metrics.json"))
    p.add_argument("--plot",type=Path)
    a=p.parse_args()
    if a.synthetic:
        if a.events or a.players: p.error("choose real or synthetic mode, not both")
        res,*_=evaluate(synthetic_profiles(),source="synthetic")
    else:
        if not a.events or not a.players: p.error("both original JSON files required")
        events=json.loads(a.events.read_bytes()); players=json.loads(a.players.read_bytes())
        frame,flow=profiles(events,players)
        res,scaler,model,full=evaluate(frame,source="wyscout_2018_mirror")
        res.update(cohort=flow,source_sha256={"events":fingerprint(a.events),"players":fingerprint(a.players)})
        sensitivity={}
        for minimum in (60,100):
            f,fl=profiles(events,players,min_events=minimum)
            overlap=full.merge(f, on="player_id",suffixes=("_main","_alt"))
            transformed=scaler.transform(f[FEATURES])
            labels=model.predict(transformed)
            sensitivity[str(minimum)]={"retained":len(f),"overlap_with_main":len(overlap),
                                       "cluster_sizes_sorted":sorted(np.bincount(labels,minlength=res["selected_k"]).tolist())}
        res["threshold_sensitivity_fixed_model"]=sensitivity
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+"\n")
    if a.plot:
        a.plot.parent.mkdir(parents=True,exist_ok=True);plot_report(res,a.plot)
    print("Aggregate metrics generated:",res["source"],"k",res["selected_k"])
if __name__=="__main__": main()
