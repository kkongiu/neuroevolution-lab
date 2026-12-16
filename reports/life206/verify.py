import json, math, statistics as s
from pathlib import Path
import sys
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
d={(r['seed'],r['mode'],r['arm']):r for r in rows}
assert len(rows)==len(d)==1024
seeds=range(246000,246064)
modes=['spread','cluster','edge','null']
arms=['sweep','nearest','shuffle','oracle']
def f(k,r): return len(r['found']) if k=='detected' else r[k]
def check(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for m in modes:
 for b in arms:
  for k,v in a['groups'][m][b].items():
   check(v,s.mean(f(k,d[i,m,b]) for i in seeds))
for b, data in a['effects'].items():
 for k, v in data.items():
  ds=[s.mean(f(k,d[i,m,'sweep'])-f(k,d[i,m,b]) for m in modes[:3]) for i in seeds]
  mid=s.mean(ds); w=1.998341*s.stdev(ds)/8
  for part,n in [('mean',mid),('lo',mid-w),('hi',mid+w)]: check(v[part],n)
for r in rows:
 assert r['maxStep']<=1.000000001 and r['energy']>=0 and r['t']<=128
 check(r['energy'],70-0.5*r['steps'])
 assert len(set(x['id'] for x in r['found']))==len(r['found'])
 assert all(math.dist(x['xy'],x['sensorAt'])<=2.800000001 for x in r['found'])
 assert r['mode']!='null' or not r['found']
assert sum(a['gates'].values())==6 and a['gates']['sweepNearNearest']==False
print('1024 ledgers; 96 group metrics; 15 paired contrasts and intervals checked')
for b in arms:
 g=[r for r in rows if r['arm']==b and r['mode']!='null'];print(b,sum(len(r['found']) for r in g),sum(r['complete'] for r in g),len(g))
