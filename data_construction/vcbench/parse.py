"""Answer parsing: strict JSON -> last JSON object in the text -> invalid; then schema checks.

Status: 'ok' = the whole reply was strict JSON and fully valid; 'repaired' = the JSON was
found inside other text, or invalid parts were dropped / normalised (see the issues
list); 'invalid' = nothing usable (answer is None).
"""
import json
import math


def extract_json(reply):
    """(obj, status): whole reply as JSON -> 'ok'; else the last {...} object that parses
    anywhere in the text -> 'repaired'; else (None, 'invalid')."""
    if not isinstance(reply, str):
        return None, "invalid"
    try:
        return json.loads(reply), "ok"
    except json.JSONDecodeError:
        pass
    dec, found, i = json.JSONDecoder(), None, reply.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(reply, i)
        except json.JSONDecodeError:
            i = reply.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = reply.find("{", end)  # skip past this object, so nested braces are not re-read
    return (found, "repaired") if found is not None else (None, "invalid")


def _match(value, allowed):
    """Exact match, else a unique case-insensitive / stripped match: (match or None, normalised?)."""
    if value in allowed:
        return value, False
    if isinstance(value, str):
        hits = [a for a in allowed if isinstance(a, str) and a.lower() == value.strip().lower()]
        if len(hits) == 1:
            return hits[0], True
    return None, False


def _scalar(obj, t):
    """obj converted to schema type t, or None if it does not fit."""
    if t is None:
        return obj
    if t == "string":
        return obj if isinstance(obj, str) else None
    if t == "boolean":
        return obj if isinstance(obj, bool) else None
    if isinstance(obj, bool) or not isinstance(obj, (int, float)) or not math.isfinite(obj):
        return None
    if t == "integer":
        return int(obj) if float(obj).is_integer() else None
    if t == "number":
        return obj
    raise ValueError(f"unsupported schema type {t!r}")


def validate(obj, schema, allow_partial=False, path="answer"):
    """Check obj against a JSON-schema subset (type, enum, properties, required,
    additionalProperties, items, uniqueItems, minItems, maxItems, minimum, maximum).

    Returns (clean, issues). Bad object properties and array items are dropped and listed.
    An object missing a required key is None unless allow_partial (then the valid part is
    kept, e.g. a panel with some genes unscored). An array outside min/maxItems is None,
    so a ranking must be a complete permutation.
    """
    t, issues = schema.get("type"), []
    if t == "object":
        if not isinstance(obj, dict):
            return None, [f"{path}: not an object"]
        props, out = schema.get("properties", {}), {}
        for k, v in obj.items():
            key, norm = _match(k, list(props))
            if key is None:
                if schema.get("additionalProperties", True) is False:
                    issues.append(f"{path}: unexpected key {k!r} dropped")
                    continue
                key = k
            if norm:
                issues.append(f"{path}: key {k!r} read as {key!r}")
            if key in out:
                issues.append(f"{path}: duplicate key {key!r} dropped")
                continue
            val, sub = validate(v, props.get(key, {}), allow_partial, f"{path}.{key}")
            issues += sub
            if val is not None:
                out[key] = val
        missing = [k for k in schema.get("required", []) if k not in out]
        if missing:
            issues.append(f"{path}: missing {missing}")
            if not (allow_partial and out):
                return None, issues
        return out, issues
    if t == "array":
        if not isinstance(obj, list):
            return None, [f"{path}: not an array"]
        out = []
        for j, v in enumerate(obj):
            val, sub = validate(v, schema.get("items", {}), allow_partial, f"{path}[{j}]")
            issues += sub
            if val is None:
                continue
            if schema.get("uniqueItems") and val in out:
                issues.append(f"{path}[{j}]: duplicate {val!r} dropped")
                continue
            out.append(val)
        lo, hi = schema.get("minItems", 0), schema.get("maxItems", math.inf)
        if not lo <= len(out) <= hi:
            return None, issues + [f"{path}: {len(out)} valid items, need {lo}..{hi}"]
        return out, issues
    val = _scalar(obj, t)
    if val is None:
        return None, [f"{path}: {obj!r} is not of type {t}"]
    if "enum" in schema:
        m, norm = _match(val, schema["enum"])
        if m is None:
            return None, [f"{path}: {val!r} is not an allowed value"]
        if norm:
            issues.append(f"{path}: {val!r} read as {m!r}")
        val = m
    if ("minimum" in schema and val < schema["minimum"]) or ("maximum" in schema and val > schema["maximum"]):
        return None, [f"{path}: {val!r} out of range"]
    return val, issues


def parse_reply(reply, schema, allow_partial=False):
    """Parse one model reply against an answer schema. Returns (answer, status, issues)."""
    obj, status = extract_json(reply)
    if obj is None:
        return None, "invalid", ["no JSON object found"]
    answer, issues = validate(obj, schema, allow_partial)
    if answer is None or answer == {}:
        return None, "invalid", issues
    return answer, ("repaired" if issues else status), issues
