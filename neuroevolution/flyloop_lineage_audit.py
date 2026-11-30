"""Audit actual R30A/R30B episode records and birth events without rewriting history."""
from neuroevolution.lineage_audit import validate_lineage

def validate_flyloop_episode(episode):
    errors = []
    records = episode.get("records", [])
    births = episode.get("births", [])
    normalized = []
    for record in records:
        normalized.append({
            "id": record.get("id"),
            "generation": record.get("generation"),
            "parent_ids": list(record.get("parents", [])) if isinstance(record.get("parents"), (list, tuple)) else None,
            "genome": record.get("genome"),
            "mutations": [],
        })
    errors.extend(validate_lineage(normalized))
    by_id = {r.get("id"): r for r in records}
    seen = set()
    for birth in births:
        child = birth.get("child")
        if child in seen:
            errors.append(f"{child}: duplicate birth event")
        seen.add(child)
        if child not in by_id:
            errors.append(f"{child}: missing offspring record")
            continue
        record = by_id[child]
        if list(record.get("parents", [])) != birth.get("parents"):
            errors.append(f"{child}: parent mismatch between birth and record")
        if record.get("generation") != birth.get("generation"):
            errors.append(f"{child}: generation mismatch")
        if record.get("born") != birth.get("time"):
            errors.append(f"{child}: birth time mismatch")
        event = birth.get("event")
        if not isinstance(event, dict):
            errors.append(f"{child}: missing reproduction event")
        elif "child_hash" in event and record.get("genome") != event["child_hash"]:
            errors.append(f"{child}: genome hash mismatch")
    for record in records:
        if isinstance(record.get("generation"), int) and record["generation"] > 0 and record.get("id") not in seen:
            errors.append(f"{record.get('id')}: missing birth event")
    return errors
