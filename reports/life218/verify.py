import json,sys,math,statistics as st
from pathlib import Path
p=Path(sys.argv[1]); d=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['env'],r['condition'],r['arm']):r for r in rows}
ss=range(258000,258016); ref=(48200,48301); target=(48611,48713); es=ref+target
cs=('flicker','burst'); bs=('native','short','recall','bandit')
assert len(rows)==len(ix)==512 and set(ix)=={(s,e,c,b) for s in ss for e in es for c in cs for b in bs}
def eff(r):return r['gain']/r['cost']
f=dict(eff=eff,net=lambda r:r['gain']-r['cost'],survival=lambda r:r['alive']/2,
 contact=lambda r:r['contacts']+r['wall'],peer_ticks=lambda r:r['contacts'],wall=lambda r:r['wall'],
 peer_onsets=lambda r:r['peer_onsets'],meals=lambda r:r['meals'])
def close(x,y): assert math.isclose(x,y,abs_tol=1e-10),(x,y)
def interval(ci,vals):
 m=st.mean(vals);h=2.131450*st.stdev(vals)/4
 for k,v in zip(('mean','lo','hi'),(m,m-h,m+h)):close(ci[k],v)
geometry={}
for r in rows:
 close(180-r['cost']+r['gain'],r['energy']);close(sum(a['energy'] for a in r['records']),r['energy'])
 assert r['alive']==sum(a['alive'] for a in r['records'])
 assert r['meals']==sum(a['meals'] for a in r['records'])<=r['supplied']<=r['scheduled_food_units']
 assert 0<=r['peer_onsets']<=r['contacts'] and r['decisions']>0
 assert r['pulses']==ix[r['seed'],r['env'],'flicker','native']['pulses']
 g=tuple(sorted(set(tuple(p[1]) for p in r['pulses'])))
 g0=geometry.setdefault(str(r['env']),g);assert g==g0
assert len(set(geometry.values()))==4 and json.loads(json.dumps(geometry))==d['geometry']
assert sum(r['decisions'] for r in rows)==d['compute']['decisions']
for c in cs:
 for k,fn in f.items():
  for e in es:
   for b in bs:close(d['means'][c][str(e)][b][k],st.mean(fn(ix[s,e,c,b]) for s in ss))
  for b in ('native','short','bandit'):
   interval(d['effects'][c][b][k],[st.mean(fn(ix[s,e,c,'recall'])-fn(ix[s,e,c,b]) for e in target) for s in ss])
 for b in ('native','short','bandit'):
  m=1.05 if b!='bandit' else 1.
  interval(d['effects'][c][b]['margin_eff'],[st.mean(eff(ix[s,e,c,'recall'])-m*eff(ix[s,e,c,b]) for e in target) for s in ss])
 interval(d['retention'][c],[st.mean(eff(ix[s,e,c,'recall']) for e in target)-.85*st.mean(eff(ix[s,e,c,'recall']) for e in ref) for s in ss])
b=d['effects']['flicker']
assert d['gates']==dict(grid=True,conservation=True,schedule=True,geometry=True,
 retention=d['retention']['flicker']['lo']>0,**{'beats_'+arm:b[arm]['margin_eff']['lo']>0 for arm in b},
 survival=b['native']['survival']['lo']>-.05,contact=b['native']['contact']['hi']<5)
print('512 ledgers, 256 means, 56 paired intervals; 5/10 independently verified.')
