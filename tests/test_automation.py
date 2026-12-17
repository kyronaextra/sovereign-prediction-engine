import copy
import unittest
from pathlib import Path
import automation as a
import engine
from mathcore import protocol

class AutomationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=engine.synthetic(240,73)
        cls.artifact,_=engine.fit(rows)
        cls.rows=[engine.observation(r) for r in rows[-12:]]
    def test_point_parity(self):
        output,report=a.run_batch(self.artifact,self.rows,draws=0,verify=True)
        self.assertEqual(report["count"],12)
        for i,r in enumerate(output):
            self.assertEqual(r["event_id"],self.rows[i]["event_id"])
            self.assertIsNone(r["scenario_mean"])
    def test_simulated_replay(self):
        x,_=a.run_batch(self.artifact,self.rows,draws=16,verify=True)
        y,_=a.run_batch(self.artifact,self.rows,draws=16,verify=True)
        self.assertEqual(x,y)
        z,_=a.run_batch(self.artifact,list(reversed(self.rows)),draws=16,verify=True)
        self.assertEqual(x,list(reversed(z)))
    def test_evidence_groups(self):
        row=copy.deepcopy(self.rows[0])
        ev=row["evidence"][0]
        row["evidence"].append(dict(ev,id="duplicate"))
        one,_=a.run_batch(self.artifact,[self.rows[0]],draws=0,verify=True)
        two,_=a.run_batch(self.artifact,[row],draws=0,verify=True)
        self.assertAlmostEqual(one[0]["probability"],two[0]["probability"])
    def test_seed_changes_scenarios_not_point(self):
        x,_=a.run_batch(self.artifact,[self.rows[0]],seed=1,draws=32)
        y,_=a.run_batch(self.artifact,[self.rows[0]],seed=2,draws=32)
        self.assertEqual(x[0]["probability"],y[0]["probability"])
        self.assertNotEqual(x[0]["scenario_mean"],y[0]["scenario_mean"])
    def test_no_ev_when_missing_price(self):
        row=copy.deepcopy(self.rows[0]);row.pop("price_micros");row.pop("cost_micros")
        x,_=a.run_batch(self.artifact,[row],draws=0)
        self.assertIsNone(x[0]["hypothetical_ev_micros_per_share"])
    def test_duplicate_ids(self):
        with self.assertRaises(ValueError): a.run_batch(self.artifact,[self.rows[0]]*2)
    def test_invalid_frame(self):
        with self.assertRaises(ValueError):protocol.parse_job("P1 0")
        with self.assertRaises(ValueError):protocol.parse_model("M1 1")
    def test_native_format_fields(self):
        cfg=a.config_frame(self.artifact)
        j,_=a.job_frame(self.artifact,self.rows[0],0,7,4)
        f=protocol.output(protocol.score(protocol.parse_model(cfg),protocol.parse_job(j)))
        self.assertEqual(len(f.split()),17)
        a.decode(f,0)

if __name__=="__main__":unittest.main()
