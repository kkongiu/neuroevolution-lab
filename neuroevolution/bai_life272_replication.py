"""LIFE272: independent passive replication of frozen LIFE271."""
import argparse
from itertools import product
import json
from pathlib import Path
from neuroevolution import bai_life271_sequence as prior

SEEDS=range(312200,312344)
WORLDS=(57139,57143,57149)
BATCH=48
BATCHES=tuple(range(3))
def expected(batch=None):
    seeds=SEEDS if batch is None else range(SEEDS.start+batch*BATCH,SEEDS.start+(batch+1)*BATCH)
    return set(product(seeds,WORLDS))

def check(rows,batch=None):
    identities=[(r["seed"],r["world"]) for r in rows]
    if len(identities)!=len(set(identities)) or set(identities)!=expected(batch):
        raise ValueError("Incomplete, duplicate, or unexpected seed/world episode")

def run(batch):
    rows=[]
    for seed,world in sorted(expected(batch)):
        _,a=prior.observe(seed,world,prior.prior.HORIZON)
        rows.append(dict(seed=seed,world=world,audit=a))
    check(rows,batch)
    out=Path("life272-parts");out.mkdir(exist_ok=True)
    (out/f"part-{batch}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    print(json.dumps(prior.summarize(rows)),flush=True)

def combine(folder):
    expected_paths={f"part-{b}.json" for b in BATCHES}
    paths=list(Path(folder).rglob("part-*.json"))
    if len(paths)!=3 or {p.name for p in paths}!=expected_paths:raise ValueError("Missing or repeated partition")
    rows=[];groups={}
    for path in sorted(paths,key=lambda p:p.name):
        batch=int(path.stem.split("-")[-1]);part=json.loads(path.read_text())
        check(part,batch);rows.extend(part);groups[str(batch)]=prior.summarize(part)
    check(rows);summary=prior.summarize(rows)
    summary["replication"]=dict(frozen_prior="LIFE271",partitions=groups,primary_landmark_seconds=.2,
        secondary_landmark_seconds=.4,criteria="coverage >=8 separate seeds per outcome and net-closure concordance over .5 and over first-step concordance; descriptive only")
    for landmark,record in summary["landmarks"].items():
        m=record["concordance"]["metrics"]
        record["supports_signal"]=bool(record["sufficient_coverage"] and m["net_closing"] is not None and m["first_closing"] is not None and m["net_closing"]>.5 and m["net_closing"]>m["first_closing"])
    out=Path("life272-output");out.mkdir(exist_ok=True)
    for n,obj in (("summary",summary),("worlds",rows)):
        (out/(n+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)

def smoke():
    assert len(expected())==432 and all(len(expected(b))==144 for b in BATCHES)
    assert set.union(*(expected(b) for b in BATCHES))==expected()
    assert not set(SEEDS)&set(prior.SEEDS) and not set(WORLDS)&set(prior.WORLDS)
    fake=[dict(seed=s,world=w) for s,w in sorted(expected(0))]
    check(fake,0)
    for corrupted in (fake[:-1],fake+[fake[0]],fake[:-1]+[dict(seed=0,world=0)]):
        try:check(corrupted,0)
        except ValueError:pass
        else:raise AssertionError("Corruption accepted")
    prior.smoke()
    print("LIFE272: frozen prior trace, partition integrity and disjoint seeds passed",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("test","run","combine"));p.add_argument("--batch",type=int,choices=BATCHES)
    p.add_argument("--parts",default="life272-parts");args=p.parse_args()
    if args.mode=="test":return smoke()
    if args.mode=="combine":return combine(args.parts)
    if args.batch is None:p.error("--batch required in run mode")
    return run(args.batch)
if __name__=="__main__":main()
