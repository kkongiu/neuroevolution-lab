import json, math, statistics as st, sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/'summary.json').read_text())
rows=json.loads((p/'world-ledgers.json').read_text())
ix={(r['seed'],r['regime'],r['condition'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==1536
seeds=range(254000,254064)
cases=('clear','center','large')
arms=('integrated','noMemory','fixedMotor','fanControl')
conditions=('steady','flicker')
assert set(ix)=={(s,g,c,b) for s in seeds for g in cases for c in conditions for b in arms}
def ck(a,b): assert math.isclose(a,b,abs_tol=1e-10),(a,b)
for c in conditions:
 for g in cases:
  for b in arms:
   for k,v in a['groups'][c][g][b].items():
    ck(v,st.mean(ix[s,g,c,b][k] for s in seeds))
 for b,field in a['effects'][c].items():
  for k,ci in field.items():
   xs=[st.mean(ix[s,g,c,'integrated'][k]-ix[s,g,c,b][k] for g in cases) for s in seeds]
   m=st.mean(xs);h=1.998341*st.stdev(xs)/8
   for k,v in zip(('mean','lo','hi'),(m,m-h,m+h)): ck(ci[k],v)
for r in rows:
 assert 0<=r['len']<=100+1e-9 and 0<=r['maxCommand']<=math.pi/4+1e-9
 assert r['arrived']==(r['t']<=100) and (not r['recalls'] or r['seen'])
 assert r['contacts']==0
 assert r['arm']!='noMemory' or r['recalls']==0
 assert r['arm']!='fixedMotor' or r['updates']==0
 ck(r['cost'],.5*r['len']+.1*r['commands'])
assert all(a['gates'].values())
print('1536 rows; 168 means and 42 paired intervals independently reproduced.')
