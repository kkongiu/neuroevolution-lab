"""LIFE264: low-reserve sensor correction, simulated ecology only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from neuroevolution import bai_life263_local_student as parent

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "experiments/bai_life264/life263-frozen.json"
FROZEN_SHA = "2fb6d67ce538a38d49a327a8d304009a98138d28c663901cc0e498c30e4b2de0"
TRAIN = range(304100, 304106)
HOLDOUT = range(304200, 304212)
TRAIN_WORLDS = (56311, 56333)
HOLDOUT_WORLDS = (56359, 56381)
SECONDS = 720
ARMS = ("local", "always", "low_only")
METRICS = (*parent.METRICS, "both_alive", "min_reserve")


def frozen_parent():
    data = FROZEN.read_bytes()
    assert sha256(data).hexdigest() == FROZEN_SHA
    model = {tuple(key): value for key, value in json.loads(data)}
    assert len(model) == 3 and not any(low(key) for key in model)
    return model


def low(key):
    # The LIFE263 energy feature is floor(E / 20) on a live agent.
    return key[2] < 2


class Gate:
    def __init__(self, model, low_only):
        self.model = model
        self.low_only = low_only
        self.calls = Counter()

    def get(self, key):
        bucket = "low" if low(key) else "high"
        self.calls[bucket + "_eligible_samples"] += 1
        if self.low_only and not low(key):
            return None
        angle = self.model.get(key)
        if angle is not None:
            self.calls[bucket + "_offers"] += 1
            if angle:
                self.calls[bucket + "_nonzero"] += 1
        return angle


def summarize_result(r):
    r = dict(r)
    r["both_alive"] = int(r["alive"] == 2)
    r["min_reserve"] = min(p["energy"] if p["alive"] else 0. for p in r["records"])
    return r


def group(seed, world, seconds, model):
    always, gated = Gate(model, False), Gate(model, True)
    def deny(*args, **kwargs):
        raise AssertionError("Training oracle called on holdout")
    with patch.object(parent, "teacher", side_effect=deny), patch.object(parent.prior, "nearest", side_effect=deny):
        a = parent.trial(seed, world, "local", seconds)
        b = parent.trial(seed, world, "student", seconds, always)
        c = parent.trial(seed, world, "student", seconds, gated)
    for k in ("founders", "pulses", "scheduled_food_units"):
        assert a[k] == b[k] == c[k], k
    for result, gate in ((b, always), (c, gated)):
        assert sum(result["offers"].values()) == sum(gate.calls[f"{bucket}_offers"] for bucket in ("low", "high"))
    assert not gated.calls["high_offers"] and not gated.calls["high_nonzero"]
    return {k: summarize_result(r) for k, r in zip(ARMS, (a, b, c))}, {
        "always": dict(always.calls), "low_only": dict(gated.calls)}


def smoke():
    assert not set(TRAIN) & set(HOLDOUT)
    assert not set(TRAIN_WORLDS) & set(HOLDOUT_WORLDS)
    assert not (set(TRAIN) | set(HOLDOUT)) & (set(parent.TRAIN) | set(parent.HOLDOUT))
    assert not (set(TRAIN_WORLDS) | set(HOLDOUT_WORLDS)) & (set(parent.TRAIN_WORLDS) | set(parent.HOLDOUT_WORLDS))
    parent_model = frozen_parent()
    fixture = {(3, 3, 1): 4, (3, 3, 2): 5, (3, 3, 4): 0}
    g = Gate(fixture, True)
    assert g.get((3, 3, 1)) == 4 and g.get((3, 3, 2)) is None and g.get((3, 3, 4)) is None
    assert Gate(fixture, False).get((3, 3, 4)) == 0
    local_rows, _ = group(304099, TRAIN_WORLDS[0], 40, {})
    assert local_rows["local"] == local_rows["always"] == local_rows["low_only"]
    replay, _ = group(304099, TRAIN_WORLDS[0], 40, parent_model)
    assert replay["local"] == replay["low_only"]
    assert {k:v for k,v in replay["always"].items() if k not in ("min_reserve","both_alive")} == parent.trial(304099, TRAIN_WORLDS[0], "student", 40, parent_model)
    print("LIFE264 threshold, parent replay, matched inputs and no oracle smoke passed", flush=True)


def save(out, name, obj):
    (out / (name + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "run"))
    args = parser.parse_args()
    if args.mode == "test":
        return smoke()
    base = frozen_parent()
    train_bins = defaultdict(Counter)
    for seed, world in product(TRAIN, TRAIN_WORLDS):
        parent.trial(seed, world, "train", SECONDS, bins=train_bins)
    low_bins = {k: counts for k, counts in train_bins.items() if low(k)}
    learned = parent.fitted(low_bins)
    model = base | learned
    out = Path("life264-output")
    out.mkdir(exist_ok=True)
    save(out, "frozen-student", sorted(model.items()))
    summary = dict(training_episodes=len(TRAIN)*len(TRAIN_WORLDS), low_samples=sum(sum(c.values()) for c in low_bins.values()),
                   low_bins_seen=len(low_bins), low_bins_accepted=len(learned), low_nonzero_bins=sum(bool(x) for x in learned.values()),
                   frozen_life263_bins=len(base), threshold=40, promotion=False)
    print(json.dumps(summary), flush=True)
    if not any(learned.values()):
        summary.update(outcome="no_supported_nonzero_low_energy_correction", holdout_episodes=0)
        save(out,"summary",summary)
        print(json.dumps(summary),flush=True)
        return
    rows = []
    for seed, world in product(HOLDOUT, HOLDOUT_WORLDS):
        arms, counters = group(seed, world, SECONDS, model)
        rows.append(dict(seed=seed, world=world, arms=arms, eligibility=counters))
    compare = {}
    for test, ref in (("low_only","local"),("low_only","always"),("always","local")):
        compare[f"{test}/{ref}"] = {m: parent.prior.ci([
            mean(r["arms"][test][m]-r["arms"][ref][m] for r in rows if r["seed"]==seed)
            for seed in HOLDOUT]) for m in METRICS}
    cells = {arm: dict(mean_net=mean(r["arms"][arm]["energy"]-180 for r in rows),
                       both_alive=sum(r["arms"][arm]["both_alive"] for r in rows))
             for arm in ARMS}
    coverage = {arm:{k:sum(r["eligibility"][arm].get(k,0) for r in rows)
                     for k in sorted({k for r in rows for k in r["eligibility"][arm]})}
                for arm in ("always","low_only")}
    signal = bool(coverage["low_only"].get("low_nonzero") and all(
        compare[f"low_only/{ref}"]["energy"]["low"] > 0
        and cells["low_only"]["both_alive"] >= cells[ref]["both_alive"]
        for ref in ("always","local")))
    summary.update(outcome="energy_signal_for_replication" if signal else "benefit_not_established",
                   groups=len(rows),holdout_episodes=len(rows)*len(ARMS),cells=cells,effects=compare,coverage=coverage)
    save(out,"summary",summary)
    save(out,"worlds",rows)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
