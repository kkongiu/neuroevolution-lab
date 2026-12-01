"""Run a real R30B episode, persist JSON, reload it, and audit ancestry."""
import argparse
import json
from pathlib import Path
from neuroevolution import flyloop_r30b as sim

def audit(r):
    records = r["records"]
    by_id = {x["id"]: x for x in records}
    assert len(by_id) == len(records), "duplicate organism ID"
    births = {x["child"]: x for x in r["births"]}
    assert len(births) == len(r["births"]), "duplicate birth event"
    assert set(births) == {x["id"] for x in records if x["generation"] > 0}
    for child, event in births.items():
        record = by_id[child]
        assert list(record["parents"]) == event["parents"], "parent mismatch"
        assert record["generation"] == event["generation"], "generation mismatch"
        assert record["born"] == event["time"], "birth time mismatch"
        assert record["genome"] == event["event"]["child_hash"], "genome mismatch"
        for parent in event["parents"]:
            assert parent in by_id, "missing parent"
            assert by_id[parent]["generation"] < record["generation"], "invalid generation"
    def check_ancestors(organism_id, active, complete):
        if organism_id in active:
            raise AssertionError("ancestry cycle")
        if organism_id in complete:
            return
        active.add(organism_id)
        for parent in by_id[organism_id]["parents"]:
            assert parent in by_id, "missing ancestor"
            check_ancestors(parent, active, complete)
        active.remove(organism_id)
        complete.add(organism_id)
    complete = set()
    for record in records:
        check_ancestors(record["id"], set(), complete)
    return {"records":len(records),"births":len(births),"max_generation":r["max_generation"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results/genealogy-smoke")
    p.add_argument("--horizon",type=int,default=1200)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    r=sim.trial(sim.SEEDS[0],sim.CONTEXTS[0],sim.INTERVALS[0],"rare",0,horizon=args.horizon)
    path=out/"episode.json"
    path.write_text(sim.g.canonical(r),encoding="utf-8")
    reloaded=json.loads(path.read_text(encoding="utf-8"))
    assert reloaded==json.loads(sim.g.canonical(r)), "roundtrip mismatch"
    report=audit(reloaded)
    (out/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    if report["births"]==0:
        raise SystemExit("INCONCLUSIVE: no births; increase horizon or select a birth-producing seed")
if __name__=="__main__":
    main()
