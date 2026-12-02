import json
from pathlib import Path
from neuroevolution import flyloop_r33b as sim

def run():
    for seed, env, predators in [(42101, 48200, 4), (42101, 48200, 6), (42101, 48301, 4), (42101, 48301, 6)]:
        tag = f"{seed}-{env}-{predators}"
        with Path(f"telemetry-r34c-{tag}.jsonl").open("w") as out:
            def checkpoint(row):
                out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()
            result = sim.episode(seed, env, 2, "pheromone", horizon=1200,
                physical_seconds=True, live_limit=48, predators=predators,
                rare=True, prey_count=12, food_multiplier=6, checkpoint=checkpoint)
        Path(f"ecosystem-r34c-{tag}.json").write_text(json.dumps(result, allow_nan=False))
        assert result["seconds"] <= 1200.00001
        generations = {"prey": 0, "predator": 0}
        for organism in result["records"]:
            species = result["species"][organism["id"]]
            generations[species] = max(generations[species], organism["generation"])
        print(json.dumps({"seed":seed,"environment":env,"initial_prey":12,
            "initial_spiders":predators,"seconds":result["seconds"],
            "births":len(result["births"]),"max_generation":generations}), flush=True)

if __name__ == "__main__":
    run()
