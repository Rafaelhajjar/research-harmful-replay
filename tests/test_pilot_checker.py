import copy
import importlib.util
import math
from pathlib import Path
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_check", ROOT / "evaluators/check_pilot.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class ScalarOracleTests(unittest.TestCase):
    def test_unit_norm_and_shared_teacher(self):
        a = 1/(2*math.sqrt(2)); z=math.sqrt(1-2*a*a)
        self.assertAlmostEqual(2*a*a+z*z, 1)
        w = c.expected(a,"full")
        self.assertAlmostEqual(sum(x*x for x in w),1)
        self.assertAlmostEqual(a*w[0]+a*w[1]+z*w[2],0)

    def test_documented_values_from_raw_scalar_predictions(self):
        a = 1/(2*math.sqrt(2))
        f_none,new_none=c.losses(c.expected(a,"none"),a,8)
        f_bad,new_bad=c.losses(c.expected(a,"x2"),a,8)
        self.assertAlmostEqual(f_none,3/196)
        self.assertAlmostEqual(f_bad,3/14)
        self.assertAlmostEqual(f_bad/f_none,14)
        self.assertEqual(new_none,0)
        self.assertEqual(new_bad,0)

    def test_controls(self):
        a = 1/(2*math.sqrt(2))
        self.assertEqual(c.losses(c.expected(a,"none"),a,8),c.losses(c.expected(a,"x1"),a,8))
        self.assertLess(c.losses(c.expected(a,"full"),a,8)[0],1e-28)

    def test_geometry_contains_harm_equal_and_help_cases(self):
        for a,sign in ((.25,1),(.5,0),(.65,-1)):
            no=c.losses(c.expected(a,"none"),a,2)[0]
            replay=c.losses(c.expected(a,"x2"),a,2)[0]
            difference=replay-no
            if sign==0:
                self.assertAlmostEqual(difference,0)
            else:
                self.assertGreater(sign*difference,0)


class ArtifactChecks(unittest.TestCase):
    def setUp(self):
        scratch=ROOT/'.research'/'checker-tests'
        scratch.mkdir(parents=True,exist_ok=True)
        tmp=tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        p=json.loads((ROOT/'protocol.json').read_text())
        self.data={'phase':'reproduce','metadata':{'python':'test','numpy':'test','platform':'test','threads':1,'seed':None},'cases':[]}
        for T in p['reproduction_T']:
            for m in p['methods']:
                w=c.expected(c.PAPER_A,m); f,n=c.losses(w,c.PAPER_A,T)
                self.data['cases'].append({'T':T,'a':c.PAPER_A,'method':m,'weights':w,
                    'reference_weights':list(w),'forgetting':f,'new_task_loss':n,
                    'gradient_steps':100,'buffer_bytes':0 if m=='none' else 64 if m=='full' else 32,
                    'elapsed_seconds':0.001})
        (self.folder/'forgetting.png').write_bytes(b'fixture')
        (self.folder/'analysis.md').write_text('fixture')

    def verify(self):
        (self.folder/'measurements.json').write_text(json.dumps(self.data))
        return c.check(self.folder,{'phase':'reproduce'})

    def test_complete_algebra_fixture_passes(self):
        self.assertEqual(self.verify()['checked_cases'],32)

    def test_wrong_metric_is_rejected(self):
        self.data['cases'][0]['forgetting']=99
        with self.assertRaises(ValueError): self.verify()

    def test_missing_case_is_rejected(self):
        self.data['cases'].pop()
        with self.assertRaises(ValueError): self.verify()

    def test_published_replay_coefficient_cannot_override_predictions(self):
        row=next(r for r in self.data['cases'] if r['method']=='x2')
        row['forgetting']=9/196
        with self.assertRaises(ValueError): self.verify()

    def test_unmatched_memory_claim_is_rejected(self):
        row=next(r for r in self.data['cases'] if r['method']=='full')
        row['buffer_bytes']=32
        with self.assertRaises(ValueError): self.verify()


if __name__ == "__main__":
    unittest.main()
