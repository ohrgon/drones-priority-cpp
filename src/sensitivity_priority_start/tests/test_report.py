import csv, importlib.util, json, random, sys, tempfile, time, unittest
from pathlib import Path
script=Path(__file__).resolve().parents[1]/'analyze.py'
spec=importlib.util.spec_from_file_location('sensitivity_report',script); mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
class ReportTest(unittest.TestCase):
 def test_map_bootstrap_matches_direct_resampling(self):
  for values, strata in [([1.,-2.,2.5,-.00001],['a','a','b','b']),([10.,2.,1.2],['a','a','a']),([-.04,.19,10.],['a','a','b'])]:
   n=80; rng=random.Random(20261201); samples=[[] for _ in range(n)]; offset=0
   for group,sz in mod.Counter(strata).items():
    for rep in range(n):samples[rep]+=[values[offset+rng.randrange(sz)] for _ in range(sz)] if sz>1 else [values[offset]]
    offset+=sz
   xs=sorted(mod.mean(x) for x in samples); actual=mod.interval(values,strata,n)
   def q(p):
    k=int(p*(n-1)); return xs[k]+(p*(n-1)-k)*(xs[k+1]-xs[k])
   for a,b in zip(actual,(q(.025),q(.975))):self.assertAlmostEqual(a,b,12)
 def test_complete_tie_and_missing(self):
  r=mod.Route
  rows={'BCD':r('BCD',False,1,1),'WLG':r('WLG',True,4,5),'test':r('test',True,3,6.000001)}
  self.assertEqual(mod.choose(rows,('BCD','WLG','test'),.5).name,'test'); self.assertIsNone(mod.choose(rows,('BCD','missing'),.5))
  self.assertFalse(mod.choose(rows,('BCD',),.5).ok)
 def test_seed_means_common_completion(self):
  r=mod.Route;m=('a','b');meta={x:('osm','','') for x in m}
  grouped={m[0]:(r('X',True,1.,2.),r('Y',False,30.,25.)),m[1]:(r('X',True,2.,3.),r('Y',True,5.,4.))};base={x:(r('A',True,2.,2.),) for x in m}
  o=mod.paired_table(grouped,base,m,meta,.5);row=next(a for a in o if a['scope']=='common_complete' and a['metric']=='T');self.assertEqual(row['n_maps'],1);self.assertAlmostEqual(row['mean_difference'],1.5)
 def test_reject_development_preview(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'p.json';p.write_text('{"profile":"development_preview"}');self.assertIsNone(mod.read_a(p)[0])
 def test_all_35_ids(self):
  self.assertEqual(len(mod.CANDIDATES),35);self.assertEqual(mod.canon('Relaxed_B6_seed77'),'B6_seed77');self.assertEqual(mod.canon('Strict_seed42'),'strict_seed42')
if __name__=='__main__':unittest.main()
