import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.')
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['mode'],r['regime'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==2304
seeds=range(248000,248064)
modes=['spread','cluster','edge']
def ck(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for g, gg in a['groups'].items():
 for m, mm in gg.items():
  for b,field in mm.items():
   for k,v in field.items(): ck(v,st.mean(ix[s,m,g,b][k] for s in seeds))
for g,gg in a['effects'].items():
 for b,field in gg.items():
  for k,c in field.items():
   values=[st.mean(ix[s,m,g,'memory'][k]-ix[s,m,g,b][k] for m in modes) for s in seeds]
   mid=st.mean(values); h=1.998341*st.stdev(values)/8
   for x,y in zip(('mean','lo','hi'),(mid,mid-h,mid+h)): ck(c[x],y)
stale=0
for r in rows:
 assert r['steps']<=128+1e-9 and r['maxStep']<=1+1e-9 and 70+r['net']>=0
 ck(r['net'],6*r['collected']-.5*r['steps'])
 assert len(set(q['id'] for q in r['pickups']))==r['collected']
 assert all(math.dist(q['xy'],q['at'])<=.45+1e-9 for q in r['pickups'])
 index={(q['id'],q['t']) for q in r['sightings']}
 for q in r['sightings']:
  assert math.dist(q['xy'],q['at'])<=2.8+1e-9 and (r['regime']=='clear' or r['regime']=='pulse' and (q['t']+r['phase'])%8<2)
 for q in r['targets']:
  age=q['t']-1-q['observationTick']
  assert 0<=age<={'memory':128,'ttl2':2,'current':0,'fixed':-1}[r['arm']] and (q['id'],q['observationTick']) in index
  assert not any(x['id']==q['id'] and x['t']<q['t'] for x in r['pickups'])
  stale+=r['regime']=='pulse' and r['arm']=='memory' and age>2
 if r['regime']=='blackout':
  assert not index and not r['targets']
  b=ix[r['seed'],r['mode'],'blackout','fixed']
  for k in ('collected','steps','net'): ck(r[k],b[k])
d=a['effects']
assert a['gates']==dict(valid=True,blackoutMatch=True,staleUsed=stale>0,pulseGain=d['pulse']['current']['collected']['lo']>0,pulseNet=d['pulse']['current']['net']['lo']>0,beyondShort=d['pulse']['ttl2']['collected']['lo']>0,clearNoninferior=d['clear']['current']['collected']['lo']>-.25)
print(2304,108,27,stale,sum(a['gates'].values()))
