"""Standalone, strict JSON/JSONL genealogy validation (no simulator integration assumed)."""
import json
from pathlib import Path


def validate_lineage(records):
    """Return violations; founders have no parents, nonfounders reference existing ancestors."""
    errors = []
    by_id = {}
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"record {i}: not an object")
            continue
        identifier = record.get("id")
        if not isinstance(identifier, str) or not identifier:
            errors.append(f"record {i}: missing string id")
            continue
        if identifier in by_id:
            errors.append(f"{identifier}: duplicate id")
        else:
            by_id[identifier] = record
    for identifier, record in by_id.items():
        generation = record.get("generation")
        parents = record.get("parent_ids")
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            errors.append(f"{identifier}: invalid generation")
        if not isinstance(parents, list) or not all(isinstance(p, str) and p for p in parents):
            errors.append(f"{identifier}: invalid parent_ids")
            continue
        if len(parents) != len(set(parents)):
            errors.append(f"{identifier}: repeated parent")
        if generation == 0 and parents:
            errors.append(f"{identifier}: founder has parents")
        if generation is not None and isinstance(generation, int) and generation > 0 and not parents:
            errors.append(f"{identifier}: nonfounder has no parents")
        if "genome" not in record or "mutations" not in record:
            errors.append(f"{identifier}: missing genome or mutations")
        for parent in parents:
            if parent not in by_id:
                errors.append(f"{identifier}: missing parent {parent}")
            elif isinstance(generation, int) and isinstance(by_id[parent].get("generation"), int):
                if by_id[parent]["generation"] >= generation:
                    errors.append(f"{identifier}: parent {parent} not earlier generation")
    state = {}
    def visit(identifier):
        if state.get(identifier) == 1:
            errors.append(f"{identifier}: ancestry cycle")
            return
        if state.get(identifier) == 2:
            return
        state[identifier] = 1
        for parent in by_id[identifier].get("parent_ids", []):
            if parent in by_id and isinstance(parent, str):
                visit(parent)
        state[identifier] = 2
    for identifier in by_id:
        if identifier not in state:
            visit(identifier)
    return errors


def load_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("organisms"), list):
        return payload["organisms"]
    raise ValueError("Expected JSON list or object with organisms list")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    violations = validate_lineage(load_records(args.path))
    for violation in violations:
        print(violation)
    if violations:
        raise SystemExit(1)
    print("Genealogy valid")
