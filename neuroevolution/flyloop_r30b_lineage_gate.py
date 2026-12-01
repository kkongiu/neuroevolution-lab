"""Read-only audit of archived R30B episodes; never changes simulation outputs."""
import argparse
import hashlib
import json
from pathlib import Path

def require(condition, message):
    if not condition:
        raise ValueError(message)

def audit(payload, experiment):
    require(bool(experiment), "missing experiment namespace")
    rows = payload["rows"]
    require(bool(rows), "empty campaign")
    global_ids = set()
    totals = dict(episodes=0, organisms=0, births=0, mutations=0, transmitted=0)
    episodes = set()
    for r in rows:
        key = tuple(r[k] for k in ("seed","env","interval","arm","rep"))
        require(key not in episodes, "duplicate episode")
        episodes.add(key)
        records = {o["id"]:o for o in r["records"]}
        require(len(records)==len(r["records"]), "duplicate organism")
        for identifier in records:
            uid = json.dumps([experiment,*key,identifier], separators=(",",":"))
            require(uid not in global_ids, "global ID collision")
            global_ids.add(uid)
        carriers = {}
        variants = {}
        for k,o in records.items():
            if o["generation"]==0:
                require(not o["parents"], "founder has parents")
                carriers[k]={}
        for birth in r["births"]:
            k=birth["child"]; e=birth["event"]; a,b=e["parents"]
            require(k in records and k not in carriers, "duplicate or missing child")
            require(a in carriers and b in carriers and a!=b, "invalid parents or birth order")
            o=records[k]
            require(list(o["parents"])==birth["parents"]==e["parents"], "parent mismatch")
            require(o["generation"]==birth["generation"]==1+max(records[p]["generation"] for p in (a,b)), "generation mismatch")
            require(o["born"]==birth["time"] and all(records[p]["born"]<=o["born"] for p in (a,b)), "birth time mismatch")
            require(o["genome"]==e["child_hash"], "genome hash mismatch")
            tags={}
            for locus in set(carriers[a])|set(carriers[b]):
                if locus.startswith("neural:"): donor=e["donors"]["neural_blocks"][0]
                elif locus.startswith("repro:"): donor=e["reproductive_donors"][locus[6:]]
                else: donor=e["donors"]["loci"][locus]
                require(type(donor) is int and donor in (0,1), "invalid donor")
                source=carriers[(a,b)[donor]]
                if locus in source: tags[locus]=source[locus]
            if "rare_mutation" in e:
                v=e["rare_mutation"]; vid=v["variant_id"]
                require(vid not in variants and v["before"]!=v["after"], "invalid mutation")
                changes=e["reproductive_mutations"] if v["locus"].startswith("repro:") else e["mutations"]
                require(any(all(c.get(f)==v[f] for f in ("locus","before","after")) for c in changes), "mutation event mismatch")
                variants[vid]=(k,v)
                tags[v["locus"]]=vid
            carriers[k]=tags
        require(set(carriers)==set(records), "missing birth")
        require(carriers==r["carrier_tags"], "inherited variant tags mismatch")
        require(set(variants)==set(r["variants"]), "variant registry mismatch")
        for vid,(origin,v) in variants.items():
            saved=r["variants"][vid]
            ids={k for k,t in carriers.items() if vid in t.values()}
            require(saved["origin"]==origin and set(saved["carrier_ids"])==ids and saved["carriers"]==len(ids) and saved["transmitted"]==len(ids)-1, "variant carrier mismatch")
            require(all(saved[f]==v[f] for f in ("locus","before","after")), "variant metadata mismatch")
            totals["transmitted"]+=len(ids)-1
        require(r["mutated_births"]==len(variants), "mutation count mismatch")
        totals["episodes"]+=1
        totals["organisms"]+=len(records)
        totals["births"]+=len(r["births"])
        totals["mutations"]+=len(variants)
    require(totals["births"]>0 and totals["mutations"]>0 and totals["transmitted"]>0, "insufficient genealogy evidence")
    return totals

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--experiment",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    raw=Path(a.archive).read_bytes()
    report=audit(json.loads(raw),a.experiment)
    report.update(experiment=a.experiment,sha256=hashlib.sha256(raw).hexdigest())
    Path(a.out).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
