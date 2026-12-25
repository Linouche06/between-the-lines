"""Measure reused dialogue text before selecting hyperparameters."""
from collections import defaultdict

from src.preprocessing import Example


def conversations(rows: list[Example]) -> dict:
    """The final prefix of each dialogue contains its complete sequence of turns."""
    return {e.dialogue: tuple(e.turns) for e in rows}


def long_turns(turns: tuple) -> list[str]:
    """Case-insensitive exact messages, ignoring very short replies."""
    return [text.strip().casefold() for _, text in turns if len(text.strip()) >= 10]


def overlaps(reference: list[Example], candidates: list[Example]) -> tuple[set, set]:
    """Return flagged candidates and every reference dialogue supporting a match."""
    owners = defaultdict(set)
    complete = defaultdict(set)
    for key, turns in conversations(reference).items():
        complete[turns].add(key)
        for line in long_turns(turns):
            owners[line].add(key)
    flagged, sources = set(), set()
    for key, turns in conversations(candidates).items():
        lines = long_turns(turns)
        matches = [line for line in lines if line in owners]
        if turns in complete or (lines and 2 * len(matches) >= len(lines)):
            flagged.add(key)
            sources.update(complete.get(turns, set()))
            for line in matches:
                sources.update(owners[line])
    return flagged, sources


def exclude(rows: list[Example], ids: set) -> list[Example]:
    """Keep or remove all turns of a dialogue together."""
    return [e for e in rows if e.dialogue not in ids]


def unique(rows: list[Example]) -> list[Example]:
    """Keep the first ID per complete ordered transcript."""
    seen, skip = set(), set()
    for key, turns in conversations(rows).items():
        if turns in seen:
            skip.add(key)
        seen.add(turns)
    return exclude(rows, skip)


def decontaminate(train: list, valid: list, test: list) -> tuple:
    """Protect test, then validation. Remove matching sources from the earlier split."""
    train, valid = unique(train), unique(valid)
    _, v_drop = overlaps(valid, test)
    valid = exclude(valid, v_drop)
    _, t_test = overlaps(train, test)
    _, t_valid = overlaps(train, valid)
    train = exclude(train, t_test | t_valid)
    assert not overlaps(train, valid)[0] and not overlaps(train, test)[0]
    assert not overlaps(valid, test)[0]
    return train, valid, test
