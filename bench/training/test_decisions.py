import copy
from pathlib import Path
import unittest

import numpy as np

from action_trials import EXPOSURES, PARENTS, parse, validate, VIEWS
from decision_replay import (ARMS, Result, intervention, load, scan, tables,
                             pose_features, reference_order)
from fit_decisions import Tree, utility


@unittest.skipUnless(
    Path(__file__).with_name("action_trials.json.gz").is_file(),
    "optional archival replay requires trial_archives.py --source",
)
class InterventionArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load()

    def test_sibling_and_payload_leakage(self):
        row = self.rows[0]
        for key in ("parent", "label", "family", "pixels"):
            r = row.copy()
            r.update(key=r["key"]+"-child", pixels="other")
            r[key] = "other" if key == "parent" else row["pixels"] if key == "pixels" else 2
            with self.assertRaises(ValueError):
                validate([row, r])
        self.assertEqual(len(self.rows), EXPOSURES)
        self.assertEqual(validate(self.rows), PARENTS)

    def test_no_graph_counts(self):
        r = next(r for r in self.rows if r["pose"] is None)
        self.assertEqual(tables([r]), [])
        with self.assertRaises(ValueError):
            validate([dict(r,views={"N":{}})])
        bad = copy.deepcopy(next(r for r in self.rows if r["views"]))
        bad["views"].pop("R")
        with self.assertRaises(ValueError):
            validate([bad])


class Interventions(unittest.TestCase):
    def test_render_must_share_original(self):
        import json
        from action_trials import rotated_parents
        parent = {"campaign":"cal", "key":"ablation-cal-v4", "pixels":"raw",
                  "label":"y", "parent":"cal/d", "family":1}
        view = dict(parent, source="raw", key="ablation-rotate-cal-v4",
                    seed=0x51906, pixels="rotated")
        self.assertEqual(next(rotated_parents([parent],[json.dumps(view)]))["campaign"], "rotate")
        for k in ["source","label","parent","family","key","seed"]:
            with self.assertRaises(ValueError):
                next(rotated_parents([parent],[json.dumps(dict(view, **{k:"other"}))]))

    def test_duplicate_and_censored_reads(self):
        def trial(identity, answer, solve=22):
            # Matching fingerprints must carry matching results. This
            # negative control intentionally assigns a false second hit.
            return dict(us=solve, paired=0,
                        reads={"00":[1,25,160,6,7,8,50,24,70,answer,answer,identity,120]})
        node = {"solves":{"A":trial("same",0),"L":trial("same",1)}}
        x = intervention(node,"AL")
        self.assertEqual((x.us,x.outcome),(164,0))
        node["solves"]["L"] = trial("different",-1)
        y = intervention(node,"AL")
        self.assertEqual((y.us,y.outcome),(284,-1))
        node["solves"]["A"] = trial("same",1)
        z = intervention(node,"AL")
        self.assertEqual((z.us,z.outcome),(142,1))
        seq = [(0,[60.,63.,67.,61.],
                {v:dict(us=8500,key=v,z=[],trials=[z],ref=[0]) for v in VIEWS})]
        result = scan(seq,8641,0)[0]
        self.assertEqual(result[1:4], (0,8641,True))
        self.assertEqual(scan(seq,8642,0)[0][1:4], (1,8642,False))

    def test_alias_and_information_boundary(self):
        first=Result(100,0,.2)
        new=Result(200,1,.8)
        seq=[(0,[31.,62.,66.,56.],
              {v:dict(key="M" if v in "CMD" else v,us=250,z=[VIEWS.index(v)],
                      ref=[0],trials=[first if v in "CMD" else new]) for v in VIEWS})]
        calls=[]
        def choose(x,z,b,h):
            calls.append((z,b,len(h)))
            return 0
        def order(x,t,h):
            return "MCDN"
        outcome=scan(seq,34000,choose,order)[0]
        self.assertEqual(outcome[1:], (1,800,False,"MN"))
        self.assertEqual(calls,[([3],33750,0),([0],33400,1)])
        self.assertEqual(reference_order(seq[0][1],34000),"MDC")
        self.assertEqual(reference_order(seq[0][1],12000),"MCD")

    def test_first_request_projection_and_deadline(self):
        from fit_decisions import conditioned
        pose = [30.,60.,62.,51.] + [0.]*11 + [36.,36.]
        for v in VIEWS:
            self.assertEqual(conditioned(v,pose,9000,[]),"M")
            self.assertEqual(conditioned(v,pose,24000,[]),"D" if v == "D" else "M")
            self.assertEqual(conditioned(v,pose,34000,[1]),v)
        self.assertEqual(conditioned("*",pose,9000,[]),"*")
        pose[:4] = [30.,31.,32.,31.]
        self.assertEqual(conditioned("R",pose,16999,[]),"R")
        self.assertEqual(conditioned("R",pose,17000,[]),"C")
        pose[8] = .90
        self.assertEqual(conditioned("R",pose,34000,[]),"R")

    def test_regularization_prefers_reference_and_wrong_is_terminal(self):
        x=np.arange(64).reshape(-1,1).astype(np.float32)
        y=np.ones((64,2,5))
        tree=Tree()
        tree.fit(x,y,np.ones(64),np.arange(64))
        self.assertEqual(tree.predict([1]).best,1)
        y[:,0,1]=0.
        self.assertGreater(utility(y)[0,0],utility(y)[0,1])
        self.assertEqual(Tree().fit(x,y,np.ones(64),np.arange(64)).predict([2]).best,0)

    def test_scoring_never_decodes_text(self):
        lines=["ENTRY "+" ".join(["1"]*22)]
        for v in VIEWS:
            lines += [f"GRAPH {v} 30 33 6. 30 40 10 1 k 5 10",
                      "SOLVE A 3 0 -2 -2 1 0",
                      "READ A 1 0 33 25 1 1 1 1 1 2 x00ff xff00 geo 25"]
        x=parse(lines,b"\x00\xff")
        self.assertEqual(x["views"]["N"]["solves"]["A"]["reads"]["00"][9:11],[1,-1])
        self.assertEqual(len(pose_features(x["pose"])),17)
        with self.assertRaises(ValueError):
            parse(lines+["MISS D 2 3"],b"ignored")


if __name__ == "__main__":
    unittest.main()
