"""Validate immutable experiment manifests without running a simulation."""
import argparse
import json
from pathlib import Path

REQUIRED = ("experiment_id", "commit_sha", "config", "seeds", "outputs", "schema_version", "baseline_id", "commands")

def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    errors = [f"missing {key}" for key in REQUIRED if key not in manifest]
    if not isinstance(manifest.get("experiment_id"), str) or not manifest.get("experiment_id"):
        errors.append("invalid experiment_id")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
        errors.append("seeds must be a nonempty list of integers")
    if not isinstance(manifest.get("outputs"), list):
        errors.append("outputs must be a list")
    if not isinstance(manifest.get("config"), dict):
        errors.append("config must be an object")
    return errors

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    args = parser.parse_args()
    errors = validate_manifest(json.loads(Path(args.manifest).read_text(encoding="utf-8")))
    for error in errors:
        print(error)
    if errors:
        raise SystemExit(1)
    print("Manifest valid")

if __name__ == "__main__":
    main()
