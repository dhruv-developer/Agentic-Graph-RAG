"""Tolerant JSON parsing for LLM replies (code fences, prose around the object, reasoning models)."""
import json
import re


def loads_llm(text: str):
    if not isinstance(text, str):
        return json.loads(text)
    try:
        return json.loads(text)
    except Exception:
        pass
    s = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON object in LLM response")
    start = min(starts)
    end = max(s.rfind("}"), s.rfind("]"))
    return json.loads(s[start:end + 1])
