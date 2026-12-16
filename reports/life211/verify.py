import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['shape'],r['regime'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==1536
seeds=range(251000,251064)
shapes=['straight','corner','return']
def ck(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
def field(r,k): return int(r['contacts']==2) if k=='both' else r[k]
for g, gg in a['groups'].items():
 for m, mm in gg.items():
  for b,ff in mm.items():
   for k,v in ff.items(): ck(v,st.mean(field(ix[s,m,g,b],k) for s in seeds))
for g,gg in a['effects'].items():
 for b,ff in gg.items():
  for k,c in ff.items():
   vals=[st.mean(field(ix[s,m,g,'cosine'],k)-field(ix[s,m,g,b],k) for m in shapes) for s in seeds]
   mid=st.mean(vals);h=1.998341*st.stdev(vals)/8
   for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
for r in rows:
 l=r['ledger']; goal=0; prev=[0,0]
 for i,e in enumerate(l,1):
  cap=math.pi if r['arm']=='ideal' else math.pi/(10 if r['regime']=='tight' else 4)
  assert e['t']==i and e['goal']==goal and abs(e['turn'])<=cap+1e-9 and 0<=e['step']<=1+1e-9 and e['from']==prev
  ck(math.dist(e['from'],e['to']),e['step'])
  assert e['reached']==(math.dist(r['goals'][goal],e['to'])<=.35+1e-10)
  goal+=e['reached'];prev=e['to']
 assert goal==r['contacts']<=2
 ck(r['distance'],sum(e['step'] for e in l));ck(r['rotation'],sum(abs(e['turn']) for e in l))
 ck(r['energy'],.5*r['distance']+.1*r['rotation'])
 assert r['elapsed']==(len(l) if goal==2 else 73)
 if r['arm']=='ideal': assert goal==2
assert all(a['gates'].values())
print('1536 trials, 120 means, 20 intervals; replay ledgers verified')
