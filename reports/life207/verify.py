import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['mode'],r['policy']):r for r in rows}
assert len(rows)==len(ix)==1024
seeds=range(247000,247064)
modes=['spread','cluster','edge','null']
def ck(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for m in modes:
 for b,field in a['groups'][m].items():
  for k,v in field.items(): ck(v,st.mean(ix[s,m,b][k] for s in seeds))
for b,field in a['effects'].items():
 for k,c in field.items():
  values=[st.mean(ix[s,m,'nearest_detour'][k]-ix[s,m,b][k] for m in modes[:3]) for s in seeds]
  mid=st.mean(values); h=1.998341*st.stdev(values)/8
  for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
for r in rows:
 assert r['steps']<=128+1e-9 and r['maxStep']<=1+1e-9 and 0<=r['collected']<=r['detected']<=4
 ck(r['net'],6*r['collected']-.5*r['steps']);ck(r['energy'],70+r['net'])
 assert len(set(q['id'] for q in r['pickups']))==r['collected']
 assert all(math.dist(q['xy'],q['at'])<=.45+1e-9 and q['t']<=128 for q in r['pickups'])
 if r['mode']=='null': assert r['detected']==r['collected']==0
for s in seeds:
 ck(ix[s,'null','nearest_detour']['steps'],ix[s,'null','nearest_fixed']['steps'])
for m in modes[:3]: assert sum(ix[s,m,'oracle']['collected']==4 for s in seeds)>=61
assert a['effects']['nearest_fixed']['collected']['lo']>0 and a['effects']['nearest_fixed']['net']['lo']>0
assert a['effects']['sweep_detour']['collected']['lo']>-.25 and all(a['gates'].values())
print('1024 ledgers, 64 group means, 8 paired intervals; seven gates verified')
