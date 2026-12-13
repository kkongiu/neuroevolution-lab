import math,collections, pathlib, hashlib, zipfile,json, statistics
from itertools import product
p=pathlib.Path("source.zip")
assert p.stat().st_size==174163 and hashlib.sha256(p.read_bytes()).hexdigest()=="8353589e9713c22bfc781b4bcf868d7df69120928d48809cd095121f9998a757"
with zipfile.ZipFile(p) as z:
 assert sorted(z.namelist())==["summary.json","worlds.json"]
 assert z.testzip() is None
 raw=json.loads(z.read("worlds.json"));s=json.loads(z.read("summary.json"))
 for n in z.namelist(): pathlib.Path(n).write_bytes(z.read(n))
arms=["localFixed","residualZero","residualZeroForecast","residualZeroRate","trustSkill","trustExperience","trustEnergy","forgetForecast"]
seeds=range(168000,168064);pattern=["stable","switch","null"];costs=[15,45];N=3072
m={(x["seed"],x["signal"],x["cost"],x["arm"]):x for x in raw}
assert len(m)==len(raw)==s["trials"]==3072 and set(m)==set(product(seeds,pattern,costs,arms))
assert s["scheduled"]==N*len(raw) and s["steps"]==sum(r["steps"] for r in raw)
for x in raw:
 assert x["scheduled"]==N and 0<x["steps"]<=N
 assert x["net"]==110*x["food"]-40*x["steps"]-x["cost"]*x["moves"]
 assert 3+x["added"]==x["food"]+x["residual"]+x["discard"]
 assert x["live"]==int(x["energy"]>0) and (not x["live"] or x["steps"]==N)
 y=x["early"]; assert y["net"]==110*y["food"]-40*y["steps"]-x["cost"]*y["moves"]
 if x.get("forecast"):
  f=x["forecast"];assert f["scored"]==x["moves"] and f["weights"]==x["steps"] and 0<=f["brier"]<=f["scored"]
  assert 0<=f["weightMin"]<=f["weightSum"]/f["weights"]+1e-12 and f["weightSum"]/f["weights"]<=f["weightMax"]+1e-12<=1+1e-12
def f(x,k): return x[k]/(100*N) if k=="net" else x[k]
def contrast(p,b,k):
 d=[f(m[i,p,45,"trustSkill"],k)-f(m[i,p,45,b],k) for i in seeds]
 a=statistics.mean(d);h=1.998340542520741*statistics.stdev(d)/8
 return a,[a-h,a+h]
a=statistics.mean(f(m[i,"null",45,"trustSkill"],"live") for i in seeds)
assert s["gates"][0]["mean"]==a and s["gates"][0]["pass"]==(a>=.5)
defs=[("null","residualZeroForecast","live",0),("null","residualZeroForecast","net",-.005),("switch","residualZeroForecast","live",-.05),("switch","residualZeroForecast","net",-.005),("null","residualZeroRate","net",0)]
for g,(p,b,k,lo) in zip(s["gates"][1:],defs,strict=True):
 a,ci=contrast(p,b,k)
 assert abs(a-g["mean"])<1e-12 and max(abs(x-y) for x,y in zip(ci,g["ci"]))<1e-12
 assert g["lo"]==lo and g["pass"]==(ci[0]>lo)
assert s["passed"]==all(g["pass"] for g in s["gates"])
stats={}
for p in pattern:
 stats[p]={}
 for arm in arms:
  r=[m[i,p,45,arm] for i in seeds]
  stat={"survivors":sum(x["live"] for x in r),"energy":statistics.mean(f(x,"net") for x in r)}
  if "forecast" in r[0]:
   fs=[x["forecast"] for x in r];weights=sum(x["weights"] for x in fs)
   stat["mean_weight"]=sum(x["weightSum"] for x in fs)/weights
   stat["weight_range"]=[min(x["weightMin"] for x in fs),max(x["weightMax"] for x in fs)]
  stats[p][arm]=stat
print(json.dumps({"steps":s["steps"],"scheduled":s["scheduled"],"trials":s["trials"],"gates":s["gates"],"stats":stats},indent=2))
