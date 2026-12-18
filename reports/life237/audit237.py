import json,itertools,statistics as st,math,os
from collections import Counter
from pathlib import Path
src=Path(__file__).parent
read=lambda k:json.loads((src/(k+'.json')).read_text())
rows,tab,s=map(read,('worlds','fit','summary'))
def near(a,b):return abs(a-b)<1e-10
ix={(r['split'],r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==s['episodes']==192
F={};H=[]
for split,offset,worlds in [('fit',277000,(52903,52919)),('holdout',277100,(52937,52951))]:
 for seed,w,d in itertools.product(range(offset,offset+12),worlds,(5,12)):
  a,b=(ix[split,seed,w,d,arm] for arm in ('native','local'))
  assert a['founders']==b['founders'] and a['pulses']==b['pulses']
  for r in (a,b):
   assert len(r['records'])==2 and sum(x['alive'] for x in r['records'])==r['alive']
   assert all(abs(x['energy']-90-x['gain']+x['cost'])<1e-6 for x in r['records'])
   assert len(r['windows'])==len({(u['pid'],u['t']) for u in r['windows']})==20
   for u in r['windows']:
    assert u['pid'] in {'A-0','A-1'} and u['t'] in range(10,110,10)
    q=[x[1] for x in u['history']]
    h=min(q)<=-.15 and max(q)>=.15
    z=u['complete'] and u['total']>=.1 and u['chord']<=.5*u['total']
    assert len(q)==5 and h==u['reversal'] and z==u['y']
    k=(r['arm'],int(u['t']>=60),int(abs(u['turn'])>=.30),int(u['forward']>=.5))
    if split=='fit':F.setdefault(k,Counter())[int(h),int(z)]+=1
    else:H.append((k,u,seed))
assert sum(sum(c.values()) for c in F.values())==s['fit']==len(H)==s['holdout']==1920
count=lambda k,h,z:F.get(k,{}).get((h,z),0)
for k,n,y,n0,y0,n1,y1 in tab:
 k=tuple(k); assert (n,y,n0,y0,n1,y1)==(sum(F[k].values()),count(k,0,1)+count(k,1,1),count(k,0,0)+count(k,0,1),count(k,0,1),count(k,1,0)+count(k,1,1),count(k,1,1))
by={s:[] for s in range(277100,277112)}
for k,u,seed in H:
 h,z=u['reversal'],u['y']
 n=[sum(count(k,j,i) for i in (0,1)) for j in (0,1)]
 p=(1+count(k,0,1)+count(k,1,1))/(2+sum(n))
 ok=min(n)>=12
 q=(8*p+count(k,h,1))/(8+n[h]) if ok else p
 delta=(p-z)**2-(q-z)**2
 assert near(p,u['p0']) and near(q,u['p1']) and near(delta,u['delta']) and ok==u['supported']
 by[seed].append(delta)
v=[st.mean(by[i]) for i in sorted(by)];m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(12)
assert all(near(a,b) for a,b in zip(v,s['by_seed'],strict=True))
assert all(near(a,b) for a,b in zip((m,m-h,m+h),s['brier_delta_ci'],strict=True))
assert sum(u['y'] for _,u,_ in H)==s['holdout_events'] and sum(not u['complete'] for _,u,_ in H)==s['missing']
assert near(sum(u['supported'] for _,u,_ in H)/len(H),s['support'])
assert sum(u['reversal'] for _,u,_ in H)==s['reversal']
assert s['gate']==(s['support']>=.25 and m>=.01 and m-h>0)
for r in rows:
 w=r.pop('windows')
 r['window_summary']={k:sum(v) for k,v in [('n',[1]*len(w)),('events',[u['y'] for u in w]),('complete',[u['complete'] for u in w]),('reversal',[u['reversal'] for u in w]),('supported',[u.get('supported',False) for u in w])]}
(src/'worlds-compact.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
print('192 episodes, 3840 forecasts reconstructed from commands and recorded endpoint metrics; 12 paired seed means')
