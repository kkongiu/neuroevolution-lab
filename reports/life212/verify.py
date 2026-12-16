import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['shape'],r['regime'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==1728
seeds=range(252000,252064)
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
   vals=[st.mean(field(ix[s,m,g,'adaptive'],k)-field(ix[s,m,g,b],k) for m in shapes) for s in seeds]
   mid=st.mean(vals);h=1.998341*st.stdev(vals)/8
   for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
def wrap(x): return math.atan2(math.sin(x),math.cos(x))
for r in rows:
 l=r['ledger']; goal=updates=0; prev=[0,0]; est=1
 for i,e in enumerate(l,1):
  pred=est if r['arm']=='adaptive' else (e['actualGain'] if r['arm']=='oracle' else 1)
  ck(e['pred'],pred); ck(e['actual'],e['actualGain']*e['cmd']); ck(wrap(e['after']-e['before']),e['actual'])
  assert e['t']==i and e['goal']==goal and abs(e['cmd'])<=math.pi/4+1e-9 and 0<=e['step']<=1+1e-9 and e['from']==prev
  ck(math.dist(e['from'],e['to']),e['step'])
  assert e['reached']==(math.dist(r['goals'][goal],e['to'])<=.35+1e-10)
  if r['arm']=='adaptive' and abs(e['cmd'])>=.05:
   est=max(.2,min(1.2,.5*est+.5*wrap(e['after']-e['before'])/e['cmd']));updates+=1
  goal+=e['reached'];prev=e['to']
 assert goal==r['contacts']<=2 and updates==r['updates']
 ck(r['cost'],.5*sum(e['step'] for e in l)+.1*sum(abs(e['cmd']) for e in l))
 assert r['elapsed']==(len(l) if goal==2 else 73)
 if r['arm']=='oracle': assert goal==2
assert all(a['gates'].values())
print('1728 records, 162 means, 36 intervals, seven gates')
