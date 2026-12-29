import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.cluster import FEATURES, profiles, evaluate, synthetic_profiles, fingerprint, quality

def event_fixture():
    players=[{"wyId":1,"role":{"code2":"MD"}},{"wyId":2,"role":{"code2":"GK"}}]
    events=[]
    for i in range(22):
        events.append({"id":i, "playerId":1, "matchId":i%2, "teamId":1,
                       "matchPeriod":"1H","eventId":8 if i<20 else 10,
                       "positions":[{"x":40},{"x":50 if i%2==0 else 40}],
                       "tags":[{"id":1801 if i%2==0 else 1802}]})
    events.append(dict(events[0],id=23,playerId=2))
    events.append(dict(events[0],id=24,matchPeriod="P"))
    return events,players

class ExtractionTests(unittest.TestCase):
    def test_known_features(self):
        e,p=event_fixture()
        f,flow=profiles(e,p,min_events=20,strict=False)
        self.assertEqual(len(f),1)
        self.assertAlmostEqual(f.iloc[0].pass_share,100*20/22)
        self.assertAlmostEqual(f.iloc[0].shot_share,100*2/22)
        self.assertEqual(f.iloc[0].pass_accuracy,50)
        self.assertEqual(f.iloc[0].forward_pass_share,50)
        self.assertEqual(f.iloc[0].mean_start_x,40)
        self.assertEqual(flow["shootout_events_excluded"],1)
        self.assertEqual(flow["outfield_players_before_threshold"],1)
    def test_reject_duplicate_event(self):
        e,p=event_fixture()
        with self.assertRaisesRegex(ValueError,"duplicate event"):
            profiles(e+e[:1],p,strict=False)
    def test_reject_duplicate_player(self):
        e,p=event_fixture()
        with self.assertRaisesRegex(ValueError,"duplicate player"):
            profiles(e,p+p[:1],strict=False)
    def test_reject_missing_metadata(self):
        e,p=event_fixture()
        with self.assertRaisesRegex(ValueError,"missing event-player"):
            profiles(e,p[:1],strict=False)
    def test_reject_partial_release(self):
        e,p=event_fixture()
        with self.assertRaisesRegex(ValueError,"complete"):
            profiles(e,p)
    def test_minimum_sample(self):
        e,p=event_fixture()
        with self.assertRaisesRegex(ValueError,"no eligible"):
            profiles(e,p,min_events=23,strict=False)
    def test_missing_pass_fields_are_excluded_from_denominator(self):
        e,p=event_fixture()
        e[0]["positions"]=[{"x":40}]
        e[1]["tags"]=[]
        f,flow=profiles(e,p,min_events=20,strict=False)
        self.assertEqual(flow["passes_without_valid_end"],1)
        self.assertEqual(flow["passes_without_unambiguous_accuracy_tag"],1)
        self.assertAlmostEqual(f.iloc[0].forward_pass_share,100*9/19)
        self.assertAlmostEqual(f.iloc[0].pass_accuracy,100*10/19)
    def test_unknown_period(self):
        e,p=event_fixture(); e[0]["matchPeriod"]="UNKNOWN"
        with self.assertRaisesRegex(ValueError,"match period"):
            profiles(e,p,strict=False)
    def test_single_match_not_eligible(self):
        e,p=event_fixture()
        for row in e: row["matchId"]=1
        with self.assertRaisesRegex(ValueError,"no eligible"):
            profiles(e,p,min_events=20,strict=False)
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"x";path.write_bytes(b"abc")
            self.assertEqual(fingerprint(path),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

class ClusteringTests(unittest.TestCase):
    def test_role_not_feature(self):
        self.assertNotIn("role",FEATURES)
        self.assertNotIn("player_id",FEATURES)
        self.assertEqual(len(FEATURES),8)
    def test_explicit_source(self):
        with self.assertRaisesRegex(ValueError,"explicit source"):
            evaluate(synthetic_profiles(),source="unknown")
    def test_nonfinite(self):
        f=synthetic_profiles(); f.loc[0,FEATURES[0]]=np.nan
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            evaluate(f,source="synthetic")
    def test_duplicate_profile(self):
        f=synthetic_profiles(); f.loc[1,"player_id"]=f.loc[0,"player_id"]
        with self.assertRaisesRegex(ValueError,"unique"):
            evaluate(f,source="synthetic")
    def test_degenerate_quality_is_null(self):
        self.assertIsNone(quality(np.zeros((3,2)),[0,0,0])["silhouette"])
    def test_reproducible_synthetic_benchmark(self):
        f=synthetic_profiles()
        a,*_=evaluate(f,source="synthetic")
        b,*_=evaluate(f.sample(frac=1,random_state=5),source="synthetic")
        self.assertEqual(a,b)
        self.assertEqual(a["selected_k"],3)
        self.assertEqual(a["players"],180)
        self.assertEqual(sum(x["players"] for x in a["profiles"]),180)
        self.assertEqual(a["source"],"synthetic")
        self.assertEqual(a["train_players"]+a["holdout_players"],180)
        self.assertGreater(a["holdout_quality"]["silhouette"],0.5)

if __name__=="__main__": unittest.main()
