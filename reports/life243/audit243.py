import collections,itertools,json,math,random,statistics as st,sys
from pathlib import Path
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
read=lambda n:json.loads((src/(n+'.json')).read_text())
f,h,W,s=map(read,('fit','predictions','worlds','summary'))
ident=lambda r:(r['seed'],r['world'],r['dose'],r['arm'])
ix={ident(w):w for w in W}
assert len(ix)==len(W)==s['episodes']==256
for split,rows,start,layouts in [('fit',f,283000,(53917,53923)),('holdout',h,283100,(53939,53951))]:
 keys=set(itertools.product(range(start,start+16),layouts,(5,12),('native','local')))
 assert keys=={ident(w) for w in W if w['split']==split}
 lookup={(ident(r),r['founder'],r['t']):r for r in rows}
 assert len(lookup)==len(rows)
 for k in keys:
  w=ix[k]
  counterpart=ix[k[:3]+(('local' if k[3]=='native' else 'native'),)]
  assert w['founders']==counterpart['founders'] and w['pulses']==counterpart['pulses']
  assert w['seconds']==120 and w['meals']==sum(q['meals'] for q in w['records'])
  for q in w['records']:
   assert abs(90+q['gain']-q['cost']-q['energy'])<1e-6
   for t in (20,50,80):
    r=lookup.pop((k,q['id'],t),None)
    assert bool(r)==(q['death'] is None or q['death']>t)
    if r:
     assert 0<=r['contacts10']<=200 and r['y'] in (0,1)
     assert 0<=r['meal20']+r['future_meals20']<=q['meals'] and r['y']==int(r['future_meals20']>0)
 assert not lookup
def cell(r):
 return (r['arm'],r['t'],math.floor(r['reserve']/30),(r['trend']>3)-(r['trend']<-3),r['contacts10']>0)
c=collections.defaultdict(list)
for r in f:c[cell(r)].append((r['meal20']>0,r['y']))
sh={}; rng=random.Random(243009)
for k,vs in sorted(c.items()):
 bits=[b for b,_ in vs];rng.shuffle(bits)
 sh[k]=list(zip(bits,[y for _,y in vs],strict=True))
prior=(1+sum(r['y'] for r in f))/(len(f)+2)
near=lambda a,b:abs(a-b)<1e-12
scores=collections.defaultdict(lambda:collections.defaultdict(list))
for r in h:
 k=cell(r); xs=c.get(k,[]); b=r['meal20']>0
 base=(8*prior+sum(y for _,y in xs))/(8+len(xs))
 n=sum(z==b for z,_ in xs)
 ok=min(n,len(xs)-n)>=3
 def est(vals):
  return (8*base+sum(y for bit,y in vals if bit==b))/(8+n) if ok else base
 assert r['supported']==ok
 assert near(r['baseline'],base) and near(r['recent'],est(xs)) and near(r['sham'],est(sh.get(k,[])))
 for m in ['baseline','sham']:
  scores[m][r['seed']].append((r[m]-r['y'])**2-(r['recent']-r['y'])**2)
for m,g in scores.items():
 v=[st.mean(g[k]) for k in sorted(g)];mu=st.mean(v);ci=2.131450*st.stdev(v)/math.sqrt(len(v)); e=s['effects'][m]
 assert all(near(x,y) for x,y in zip(v,e['by_seed'],strict=True))
 assert near(mu,e['mean']) and near(mu-ci,e['low']) and near(mu+ci,e['high'])
assert (len(f),len(h),sum(r['supported'] for r in h),sum(r['y'] for r in h),sum(bool(r['meal20']) for r in h))==(768,768,39,357,293)
assert s['gate'] is (len(scores['baseline'])==16 and len(h)>=384 and 39>=.25*len(h) and s['effects']['baseline']['mean']>=.01 and min(e['low'] for e in s['effects'].values())>0)
assert not s['promotion']
print('LIFE243 audit: 256 ledgers, 1536 windows, 2304 held-out probabilities and both effects verified')
