import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['mode'],r['regime'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==4608
seeds=range(250000,250064)
ref=['spread','cluster','edge']; modes=['axis','annulus','quadrant']
def ck(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for g, gg in a['groups'].items():
 for m, mm in gg.items():
  for b,field in mm.items():
   for k,v in field.items(): ck(v,st.mean(ix[s,m,g,b][k] for s in seeds))
for g,gg in a['effects'].items():
 for b,field in gg.items():
  for k,c in field.items():
   vals=[st.mean(ix[s,m,g,'recall'][k]-ix[s,m,g,b][k] for m in modes) for s in seeds]
   mid=st.mean(vals); h=1.998341*st.stdev(vals)/8
   for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
for r in rows:
 base=ix[r['seed'],r['mode'],'stable','blank']
 assert r['known']==base['known'] and r['scoutSteps']==base['scoutSteps']
 assert 0<=r['scoutSteps']<=r['steps']<=128+1e-9 and 0<=r['maxStep']<=1+1e-9 and 70+r['net']>=0
 ck(r['net'],6*r['collected']-.5*r['steps'])
 assert len(set(q['id'] for q in r['pickups']))==r['collected']
 assert all(math.dist(q['xy'],q['at'])<=.45+1e-9 and 1<=q['t']<=48 for q in r['pickups'])
 assert all(math.dist(q['xy'],q['at'])<=2.8+1e-9 and 0<=q['t']<=48 for q in r['known'])
 if r['arm']=='recall': assert sorted(r['pursued'])==sorted(q['xy'] for q in r['known'])
 if r['arm']=='blank': assert not r['pursued']
 if r['regime']=='empty': assert not r['collected']
d=a['effects']
assert all(a['groups']['stable'][m]['oracle']['collected']>=2 for m in modes)
assert d['stable']['blank']['collected']['lo']>0 and d['stable']['rotated']['collected']['lo']>0 and d['stable']['blank']['net']['lo']>0 and d['shifted']['blank']['net']['lo']>-3
vals=[st.mean(ix[s,m,'stable','recall']['collected'] for m in modes)-.85*st.mean(ix[s,m,'stable','recall']['collected'] for m in ref) for s in seeds]
mid=st.mean(vals); h=1.998341*st.stdev(vals)/8
for k,v in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(a['transfer'][k],v)
assert mid-h>=0
assert len(a['gates'])==8 and all(a['gates'].values())
print('4608 records, 216 means, 19 intervals, 8 gates')
