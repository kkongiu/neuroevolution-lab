import cmath,json,math,statistics as st,itertools
from pathlib import Path
src=Path(__file__).parent
read=lambda k:json.loads((src/(k+'.json')).read_text())
rows,s=map(read,('worlds','summary'))
def near(a,b):return abs(a-b)<1e-10
ix={(r['split'],r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==s['episodes']==192
groups={}
for split,offset,worlds in [('fit',279000,(53401,53419)),('holdout',279100,(53437,53461))]:
 for seed,w,d in itertools.product(range(offset,offset+12),worlds,(5,12)):
  a,b=(ix[split,seed,w,d,arm] for arm in ('native','local'))
  assert a['founders']==b['founders'] and a['pulses']==b['pulses']
  for r in (a,b):
   assert len(r['records'])==2 and sum(x['alive'] for x in r['records'])==r['alive']
   assert all(abs(x['energy']-90-x['gain']+x['cost'])<1e-6 for x in r['records'])
   assert len(r['windows'])==len({(u['id'],u['tick']) for u in r['windows']})==16
   for u in r['windows']:
    assert u['id'] in {'A-0','A-1'} and u['tick'] in range(50,450,50)
    assert u['complete'] and len(u['planned'])==len(u['applied'])==20
    groups.setdefault((split,r['arm']),[]).append((seed,u))
def z(u,n,g):
 h=0.;v=0j
 for f,q in u[n.split('_')[0]]:
  da=.2*g*math.tanh(1.6*q)
  v+=cmath.rect(.2/(1+math.exp(-1.6*f)),h+da/2)
  h+=da
 return v
N=('planned_straight','planned_curve','applied_straight','applied_curve')
assert sum(len(groups['fit',a]) for a in ('native','local'))==s['fit']==1536
assert sum(len(groups['holdout',a]) for a in ('native','local'))==s['holdout']==1536 and not s['incomplete']
errs={i:{n:[] for n in N} for i in range(279100,279112)}
for arm in ('native','local'):
 for n in N:
  trials=[]
  for g in (0.,) if n.endswith('_straight') else (.5,1.,1.5,2.,3.,4.):
   points=[(z(u,n,g),complex(*u['truth'])) for _,u in groups['fit',arm]]
   k=max(0.,sum((a.conjugate()*b).real for a,b in points)/sum(abs(a)**2 for a,_ in points))
   trials.append((sum(abs(a*k-b)**2 for a,b in points),g,k))
  _,g,k=min(trials);a,b=s['calibration'][arm][n]
  assert near(g,a) and near(k,b)
  for seed,u in groups['holdout',arm]:
   err=abs(k*z(u,n,g)-complex(*u['truth']))
   assert near(err,u['error'][n]);errs[seed][n].append(err)
for n in N[:-1]:
 d=[st.mean(a-b for a,b in zip(u[n],u[N[-1]],strict=True)) for u in errs.values()]
 m=st.mean(d);h=2.200985*st.stdev(d)/math.sqrt(12);a=s['comparisons'][n]
 assert all(near(i,j) for i,j in zip(d,a['by_seed'],strict=True))
 assert all(near(i,j) for i,j in zip((m,m-h,m+h),a['difference'],strict=True))
 assert near(st.mean(st.mean(x[n]) for x in errs.values()),a['baseline'])
assert sum(a!=b for (sp,_),data in groups.items() if sp=='holdout' for _,u in data for a,b in zip(u['planned'],u['applied'],strict=True))==s['changed_commands_holdout']
assert s['gate']==all(v['difference'][0]>=.1*v['baseline'] and v['difference'][1]>0 for v in s['comparisons'].values())
assert not s['promotion'] and not s['gate']
for r in rows:
 w=r.pop('windows')
 r['window_summary']={'n':len(w),'complete':sum(u['complete'] for u in w)}
 if r['split']=='holdout':r['window_summary']['mean_error']={n:st.mean(u['error'][n] for u in w) for n in N}
(src/'worlds-compact.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
print('192 matched worlds, 3072 windows, 8 recalibrations, 6144 holdout vector errors, 36 seed-level differences')
