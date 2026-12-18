import collections,itertools,json,math,random,statistics as st
from pathlib import Path
src=Path(__file__).parent
read=lambda n:json.loads((src/(n+'.json')).read_text())
f,h,W,s=map(read,('fit','predictions','worlds','summary'))
near=lambda a,b:abs(a-b)<1e-12
K=lambda r:(r['seed'],r['world'],r['dose'])
groups={x[0]:list(x[1]) for x in [('fit',f),('holdout',h)]}
widx={(r['split'],*K(r)):r for r in W}
assert len(W)==len(widx)==s['episodes']==128
for split,j,worlds in [('fit',281000,(53711,53719)),('holdout',281100,(53731,53759))]:
 ix={(K(r),r['id'],r['t']):r for r in groups[split]}
 keys=set(itertools.product(range(j,j+16),worlds,(5,12)))
 assert len(ix)==len(groups[split])==384 and {(z,b,c) for a,z,b,c in widx if a==split}==keys
 for k in keys:
  row=widx[split,*k]; assert row['seconds']==120 and row['alive']==2
  for x in row['records']:
   assert abs(90+x['gain']-x['cost']-x['energy'])<1e-6
   for t in (35,65,95):
    v=ix[k,x['id'],t]
    assert 0<=v['prior_meals']<=v['meals']<=v['end_meals']<=x['meals']
    assert len(v['smell'])==3 and all(0<=a<=1 for a in v['smell'])
    assert not v['dead_before_end']
label=lambda a:int(a['end_meals']!=a['meals'])
cut=st.median(v['smell'][-1] for v in f)
assert near(cut,s['fit_median'])
def encode(r):
 a,b,c=r['smell']
 return (r['t'],math.floor(r['reserve']/30),r['meals']>r['prior_meals'],c>cut),2*c>a+b
cells=collections.defaultdict(list)
for r in f:
 k,b=encode(r);cells[k].append((b,label(r)))
rng=random.Random(241009);pop=(1+sum(map(label,f)))/(2+len(f));sh={}
for k in sorted(cells):
 bits=[b for b,_ in cells[k]];rng.shuffle(bits)
 sh[k]=list(zip(bits,[x[1] for x in cells[k]],strict=True))
out=collections.defaultdict(lambda:collections.defaultdict(list))
for r in h:
 k,b=encode(r);data=cells.get(k,[])
 p=(8*pop+sum(z for _,z in data))/(8+len(data))
 bins=collections.Counter(w for w,_ in data)
 ok=min(bins[True],bins[False])>=3
 assert (b,ok,k[-1],label(r))==(r['rising'],r['supported'],r['high'],r['y'])
 def smoothed(xs):
  return (8*p+sum(z for w,z in xs if w==b))/(8+bins[b]) if ok else p
 assert near(r['baseline'],p) and near(r['trend'],smoothed(data)) and near(r['sham'],smoothed(sh.get(k,[])))
 for m in ['baseline','sham']:
  out[m][r['seed']].append((r[m]-r['y'])**2-(r['trend']-r['y'])**2)
for name,vs in out.items():
 ds=[st.mean(v) for _,v in sorted(vs.items())];m=st.mean(ds);q=2.200985*st.stdev(ds)/math.sqrt(16)
 a=s['effect'][name]
 assert all(near(x,y) for x,y in zip(ds,a['by_seed'],strict=True))
 assert near(m,a['mean']) and near(m-q,a['low']) and near(m+q,a['high'])
assert sum(v['y'] for v in h)==s['events']==147
assert sum(v['supported'] for v in h)==s['supported_holdout']==326
assert not s['gate'] and not s['promotion']
print('128 episodes, 768 windows, all fits and predictions reconstructed, 32 paired seed differences')
