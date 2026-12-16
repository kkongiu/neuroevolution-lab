import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['regime'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==768
seeds=range(253000,253064)
modes=['center','offset','large']
def ck(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for g, gg in a['groups'].items():
 for b,field in gg.items():
  for k,v in field.items(): ck(v,st.mean(ix[s,g,b][k] for s in seeds))
for b,field in a['effects'].items():
 for k,c in field.items():
  vals=[st.mean(ix[s,g,'boundary'][k]-ix[s,g,b][k] for g in modes) for s in seeds]
  mid=st.mean(vals);h=1.998341*st.stdev(vals)/8
  for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
for r in rows:
 assert 0<=r['len']<=100+1e-9 and 0<=r['turns']<=25*math.pi+1e-9
 assert r['contacts']==0 and (r['minGap'] is None or r['minGap']>=-1e-9)
 ck(r['cost'],.5*r['len']+.1*r['turns'])
 assert r['arrived']==(r['t']<=100)
 if r['regime']=='clear':
  assert r['arrived'] and not r['detects']
  for k in ('t','len','contacts','cost'): ck(r[k],ix[r['seed'],'clear','direct'][k])
assert all(a['gates'].values())
print('768 rows, 60 means, 10 intervals; checks passed')
