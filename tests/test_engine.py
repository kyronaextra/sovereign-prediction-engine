import copy
import math
import unittest
import engine as e

class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=e.synthetic(400,73)
        cls.a,cls.report=e.fit(cls.rows)
        cls.row=e.observation(cls.rows[-1])
    def test_bayesian_odds_and_grouping(self):
        r=copy.deepcopy(self.row)
        r["prior"]=.5
        r["evidence"]=[{"id":"a","group":"duplicate","log_lr":math.log(2)},{"id":"b","group":"duplicate","log_lr":math.log(2)}]
        p,_=e.bayes(r)
        self.assertAlmostEqual(p,2/3)
        r["evidence"][1]["group"]="independent"
        self.assertAlmostEqual(e.bayes(r)[0],.8)
    def test_entropy(self):
        self.assertEqual(e.entropy(.5),1.)
        self.assertEqual(e.entropy(0),0.)
        self.assertEqual(e.entropy(1),0.)
    def test_deterministic_replay(self):
        a=e.predict(self.a,self.row,draws=64)
        self.assertEqual(a,e.predict(self.a,self.row,draws=64))
        self.assertTrue(0<=a["probability"]<=1)
        lo,hi=a["input_interval_fixed_markov"]
        self.assertLessEqual(lo,a["probability"])
        self.assertLessEqual(a["probability"],hi)
        self.assertAlmostEqual(sum(a["components"]["temporal_state_distribution"]),1.)
        self.assertLessEqual(a["scenario_interval_90"][0],a["scenario_interval_90"][1])
    def test_identity_separation(self):
        row=copy.deepcopy(self.row); row["estimator"]["model_id"]="changed-model"
        with self.assertRaisesRegex(ValueError,"identity differs"): e.predict(self.a,row,draws=4)
    def test_reject_future_evidence_and_labels(self):
        row=copy.deepcopy(self.row); row["evidence"][0]["observed_at"]=row["as_of"]+1
        with self.assertRaises(ValueError): e.predict(self.a,row,draws=4)
        with self.assertRaises(ValueError): e.predict(self.a,self.rows[-1],draws=4)
    def test_no_temporal_overlap(self):
        parts=e.partition(self.rows)
        for left,right in zip(parts,parts[1:]):
            self.assertLess(max(r["resolution_at"] for r in left),min(r["as_of"] for r in right))
        with self.assertRaises(ValueError): e.predict(self.a,e.observation(self.rows[0]),draws=4)
    def test_holdout_labels_cannot_change_artifact(self):
        changed=copy.deepcopy(self.rows)
        for row in changed[int(len(changed)*.82):]: row["outcome"]=1-row["outcome"]
        another,report=e.fit(changed)
        self.assertEqual(self.a,another)
        self.assertNotEqual(self.report["holdout_hash"],report["holdout_hash"])
    def test_fixed_point_boundaries(self):
        self.assertEqual(e.expected_value(1<<31,490000,10000),0)
        self.assertEqual(e.expected_value(1,1,0),-1)
        self.assertEqual(e.expected_value(e.SCALE,400000,1000),599000)
        self.assertEqual(e.expected_value(0,400000,1000),-401000)
    def test_tampered_artifact_rejected(self):
        a=copy.deepcopy(self.a); a["calibration"][0]+=1
        with self.assertRaisesRegex(ValueError,"digest mismatch"): e.predict(a,self.row,draws=4)
    def test_interval_extremes(self):
        row=copy.deepcopy(self.row)
        row["prior_bounds"]=[0,1]; row["model_bounds"]=[0,1]
        lo,hi=e.interval(self.a,row,e.markov(self.a["markov"],row)[0])
        self.assertLessEqual(lo,hi)
        for p0 in [.001,.15,.5,.9,.999]:
            for model in [.001,.1,.5,.85,.999]:
                r=dict(row,prior=p0,model_probability=model)
                val=e.blend(self.a,e.vector(r,self.a["markov"]))[1]
                self.assertLessEqual(lo-1e-12,val); self.assertLessEqual(val,hi+1e-12)

if __name__=="__main__": unittest.main()
