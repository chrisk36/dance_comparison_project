"""frontend/src/types.ts mirrors the Python models by hand (TypeScript can't import them).
These checks make the Python side the single source of truth: if a field or an allowed value
changes in Python and not in types.ts (or the other way round), this fails."""
import re
import typing
import pytest
from pydantic import BaseModel

import server.app as server
from dancecv import calibration, coach, contract, facts
from dancecv.config import REPO_ROOT

TYPES_TS = (REPO_ROOT / "frontend" / "src" / "types.ts").read_text()

# TypeScript interface -> the model it mirrors.
MODELS: dict[str, type[BaseModel]] = {
    "Alignment": contract.Alignment,
    "Reason": contract.Reason,
    "LimbError": contract.LimbError,
    "PartBreakdown": contract.PartBreakdown,
    "Explanation": contract.Explanation,
    "Segment": contract.Segment,
    "Span": contract.Span,
    "DancerTrack": contract.DancerTrack,
    "Seed": contract.Seed,
    "VideoDancers": contract.VideoDancers,
    "DancerPair": contract.DancerPair,
    "Dancers": contract.Dancers,
    "Results": contract.Results,
    "FreestyleSpan": contract.FreestyleSpan,
    "FreestyleMarks": contract.FreestyleMarks,
    "JobStatus": server.JobStatus,
    "Fact": facts.Fact,
    "FactSheet": facts.FactSheet,
    "Tip": coach.Tip,
    "MomentAdvice": coach.MomentAdvice,
    "Coaching": coach.Coaching,
    "ChatTurn": coach.ChatTurn,
    "ChatReply": coach.ChatReply,
}

# TypeScript union type -> the Python Literal it mirrors.
LITERALS = {
    "BodyPart": set(contract.BODY_PARTS),
    "ReasonKind": set(typing.get_args(contract.ReasonKind)),
    "JobState": set(typing.get_args(server.Status)),
    "RatingLabel": set(typing.get_args(calibration.Label)),
}


def ts_interfaces() -> dict[str, tuple[str | None, set[str]]]:
    """name -> (parent interface, field names) for every `export interface` in types.ts."""
    out = {}
    for m in re.finditer(r"export interface (\w+)(?: extends (\w+))? \{\n(.*?)\n\}", TYPES_TS, re.S):
        body = re.sub(r"/\*.*?\*/|//[^\n]*", "", m.group(3), flags=re.S)
        fields = set()
        depth = 0
        for line in body.splitlines():
            if depth == 0:
                f = re.match(r"\s*(\w+)\??:", line)
                if f:
                    fields.add(f.group(1))
            depth += line.count("{") - line.count("}")
        out[m.group(1)] = (m.group(2), fields)
    return out


def ts_fields(name: str, interfaces=None) -> set[str]:
    interfaces = interfaces or ts_interfaces()
    parent, fields = interfaces[name]
    return fields | (ts_fields(parent, interfaces) if parent else set())


def model_fields(model: type[BaseModel]) -> set[str]:
    return {f.alias or name for name, f in model.model_fields.items()}


def ts_union(name: str) -> set[str]:
    """Values of `export type Name = 'a' | 'b'`, or of the `as const` array a type is derived from."""
    m = re.search(rf"export type {name} = \(typeof (\w+)\)\[number\]", TYPES_TS)
    if m:
        m = re.search(rf"export const {m.group(1)} = \[([^\]]+)\] as const", TYPES_TS)
    else:
        m = re.search(rf"export type {name} = ([^\n]+)", TYPES_TS)
    return set(re.findall(r"'([^']+)'", m.group(1)))


@pytest.mark.parametrize("name", MODELS)
def test_interface_matches_model(name):
    py = model_fields(MODELS[name])
    ts = ts_fields(name)
    assert ts - py == set(), f"types.ts {name} has fields Python doesn't: {sorted(ts - py)}"
    assert py - ts == set(), f"types.ts {name} is missing fields: {sorted(py - ts)}"


@pytest.mark.parametrize("name", LITERALS)
def test_union_matches_literal(name):
    assert ts_union(name) == LITERALS[name]
