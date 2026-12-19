"""LIFE265 passive low-reserve food-opportunity audit of the unchanged odor policy."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
from unittest.mock import patch

from neuroevolution import bai_life263_local_student as parent

SEEDS = range(305200, 305212)
WORLDS = (56417, 56453)
SECONDS = 720
THRESHOLD = 40.
RADIUS = parent.prior.RADIUS
FEED_RADIUS = .55  # flyloop_r33b.feed
DECISION_STEP = 4 * parent.SIM.DT
EPS = 1e-8


class Ledger:
    def __init__(self):
        self.open = {}
        self.last = {}
        self.windows = defaultdict(list)
        self.counts = defaultdict(Counter)

    def decide(self, subject, t, energy, distance):
        c = self.counts[subject]
        if energy >= THRESHOLD:
            self.open.pop(subject, None)
            self.last.pop(subject, None)
            return
        c["low_decisions"] += 1
        near = distance <= RADIUS
        record = {"t": t, "near": near, "sampled_by_policy": False, "directional_odor": False}
        self.last[subject] = record
        if not near:
            self.open.pop(subject, None)
            return
        key = self.open.get(subject)
        if key is None or t-key["last"] > DECISION_STEP+EPS:
            key = dict(start=t, last=t, decisions=0, measured=0, direction=0, meals=0,
                       low_meals=0, feed_radius_decisions=0, min_distance=distance)
            self.open[subject] = key
            self.windows[subject].append(key)
        key["last"] = t
        key["decisions"] += 1
        key["min_distance"] = min(key["min_distance"], distance)
        key["feed_radius_decisions"] += int(distance <= FEED_RADIUS)
        c["low_near_decisions"] += 1
        c["low_at_feed_radius"] += int(distance <= FEED_RADIUS)

    def scent(self, subject, t, directional):
        rec = self.last.get(subject)
        # High-energy calls are not part of this audit.
        if rec is None or abs(rec["t"]-t) > EPS:
            return
        assert not rec["sampled_by_policy"]
        rec["sampled_by_policy"] = True
        rec["directional_odor"] = directional
        c = self.counts[subject]
        c["low_sensed_decisions"] += 1
        c["low_directional_decisions"] += int(directional)
        if rec["near"]:
            key = self.open[subject]
            key["measured"] += 1
            key["direction"] += int(directional)

    def meal(self, subject, t, pre_energy):
        c = self.counts[subject]
        c["all_meals"] += 1
        c["all_low_meals"] += int(pre_energy < THRESHOLD)
        key = self.open.get(subject)
        # Attribute to its most recent low/near decision, within its action interval.
        if key is not None and 0 <= t-key["last"] < DECISION_STEP-EPS:
            key["meals"] += 1
            key["low_meals"] += int(pre_energy < THRESHOLD)
            c["matched_meals"] += 1
            c["matched_low_meals"] += int(pre_energy < THRESHOLD)

    def per_founder(self, subject):
        windows = self.windows[subject]
        return dict(self.counts[subject], opportunities=len(windows),
                    opportunities_measured=sum(w["measured"] > 0 for w in windows),
                    opportunities_directional=sum(w["direction"] > 0 for w in windows),
                    opportunities_low_meal=sum(w["low_meals"] > 0 for w in windows),
                    opportunities_direction_and_low_meal=sum(w["direction"] > 0 and w["low_meals"] > 0 for w in windows),
                    opportunities_at_feed_radius=sum(w["feed_radius_decisions"] > 0 for w in windows))


def observe(seed, world, seconds):
    ledger, stamp = Ledger(), {}
    agent = parent.prior.BASE_AGENT
    original_decide, original_sensor, original_feed = agent.decide, parent.sensor_state, parent.SIM.feed

    def decide(a, food, snapshot, t, mode):
        k, body = a.individual.individual_id, a.w.body
        stamp[k] = t
        distance = min((math.dist((body.x, body.y), p) for p in food), default=math.inf) if body.energy < THRESHOLD else math.inf
        ledger.decide(k, t, body.energy, distance)
        return original_decide(a, food, snapshot, t, mode)

    def sensor(a):
        state = original_sensor(a)
        k = a.individual.individual_id
        ledger.scent(k, stamp[k], state is not None)
        return state

    def feed(agents, food, t):
        before = {a.individual.individual_id: (a.meals, a.w.body.energy) for a in agents}
        result = original_feed(agents, food, t)
        for a in agents:
            k = a.individual.individual_id
            n, energy = before[k]
            if a.meals != n:
                assert a.meals == n+1
                ledger.meal(k, t, energy)
        return result

    with patch.object(agent, "decide", decide), patch.object(parent, "sensor_state", sensor), patch.object(parent.SIM, "feed", feed):
        raw = parent.trial(seed, world, "local", seconds)
    for r in raw["records"]:
        key = r["id"]
        assert ledger.counts[key]["all_meals"] == r["meals"]
        q = ledger.per_founder(key)
        assert q["opportunities_directional"] <= q["opportunities_measured"] <= q["opportunities"]
        assert q.get("matched_low_meals",0) <= q.get("all_low_meals",0) <= r["meals"]
    return raw, ledger


def smoke():
    l = Ledger()
    l.decide("a",0,39.,1.4); l.scent("a",0,False)
    l.decide("a",DECISION_STEP,39.,.6); l.scent("a",DECISION_STEP,True); l.meal("a",DECISION_STEP,39.)
    l.decide("a",2*DECISION_STEP,40.,.3); l.meal("a",2*DECISION_STEP,39.)
    l.decide("a",3*DECISION_STEP,39.,2.); l.scent("a",3*DECISION_STEP,True)
    l.decide("a",4*DECISION_STEP,39.,.5)
    a = l.per_founder("a")
    assert a["opportunities"] == 2 and a["opportunities_directional"] == 1
    assert a["all_low_meals"] == 2 and a["matched_low_meals"] == 1 and a["opportunities_at_feed_radius"] == 1
    for s,w,threshold in zip((305090,305091),WORLDS,(40.,91.)):
        # Test-only threshold 91 exercises the low-energy hook from the first decision.
        with patch(__name__ + ".THRESHOLD", threshold):
            actual, observed = observe(s,w,40)
        assert actual == parent.trial(s,w,"local",40), "Passive hook changed outcomes"
        if threshold == 91.:
            assert all(observed.counts[f["id"]]["low_decisions"] for f in actual["records"])
    print("LIFE265 episode boundaries, meal attribution and unchanged replay passed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("test", "run"))
    args = p.parse_args()
    if args.mode == "test":
        return smoke()
    rows = []
    total = Counter()
    by_seed = defaultdict(Counter)
    for seed,world in product(SEEDS,WORLDS):
        raw, ledger = observe(seed,world,SECONDS)
        founders = []
        for record in raw["records"]:
            k = record["id"]
            q = ledger.per_founder(k)
            founders.append(dict(id=k, totals=q, windows=ledger.windows[k]))
            total.update(q); by_seed[seed].update(q)
        rows.append(dict(seed=seed,world=world,founders=founders,alive=raw["alive"],end_energy=raw["energy"]))
    summary = dict(episodes=len(rows), founders=2*len(rows), horizon_seconds=SECONDS,
                   decision_interval_seconds=DECISION_STEP, threshold=THRESHOLD,
                   opportunity_radius=RADIUS, actual_feed_radius=FEED_RADIUS,
                   totals=dict(total), seeds=len(by_seed),
                   seeds_with_low_decisions=sum(d["low_decisions"]>0 for d in by_seed.values()),
                   seeds_with_opportunities=sum(d["opportunities"]>0 for d in by_seed.values()),
                   seeds_with_directional_opportunities=sum(d["opportunities_directional"]>0 for d in by_seed.values()),
                   seeds_with_low_meal_opportunities=sum(d["opportunities_low_meal"]>0 for d in by_seed.values()),
                   by_seed={k:dict(v) for k,v in by_seed.items()}, training=False, promotion=False)
    out = Path("life265-output")
    out.mkdir(exist_ok=True)
    for name,obj in (("summary",summary),("worlds",rows)):
        (out/(name+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "by_seed"}),flush=True)


if __name__ == "__main__":
    main()
