import json, math, sys, statistics as st
from pathlib import Path
p=Path(sys.argv[1]); a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
ss=range(255000,255016); es=(48200,48301); cs=('steady','flicker'); bs=('native','sham','recall')
assert len(rows)==len(ix)==192 and set(ix)=={(s,e,c,b) for s in ss for e in es for c in cs for b in bs}
f=dict(eff=lambda r:r['gain']/r['cost'],net=lambda r:r['gain']-r['cost'],
 survival=lambda r:r['alive']/2,contacts=lambda r:r['contacts']+r['wall'],meals=lambda r:r['meals'])
def close(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
for r in rows:
 close(180-r['cost']+r['gain'],r['energy'])
 close(sum(x['energy'] for x in r['records']),r['energy'])
 assert r['alive']==sum(x['alive'] for x in r['records'])
 assert r['meals']==sum(x['meals'] for x in r['records'])<=r['supplied']<=r['scheduled_food_units']
 assert r['pulses']==ix[r['seed'],r['env'],'steady','native']['pulses']
for c in cs:
 for s in ss:
  for e in es:
   a0,b0=(ix[s,e,c,b] for b in bs[:2])
   assert {k:v for k,v in a0.items() if k not in ('arm','recalls')}=={k:v for k,v in b0.items() if k not in ('arm','recalls')}
 for k,fn in f.items():
  for b in bs: close(a['means'][c][b][k],st.mean(fn(ix[s,e,c,b]) for s in ss for e in es))
  ds=[st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,'native']) for e in es) for s in ss]
  m=st.mean(ds); h=2.131450*st.stdev(ds)/4
  for key,v in zip(('mean','lo','hi'),(m,m-h,m+h)):close(a['effects'][c][k][key],v)
x=sum(ix[s,e,'flicker','recall']['recalls']>0 for s in ss for e in es)
assert x==a['exposure']==32
d=a['effects']['flicker']
assert a['gates']==dict(grid=True,parity=True,conservation=True,same_schedule=True,bounded=True,
 exposed=x>=16,efficiency=d['eff']['lo']>0,survival=d['survival']['lo']>-.05,contact=d['contacts']['hi']<5)
print('192 ledgers, 30 means, 10 paired intervals verified; 8/9 gates.')
