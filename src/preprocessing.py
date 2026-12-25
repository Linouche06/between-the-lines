"""One example per reaction, using only the conversation up to that point."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ALIASES = {"happy": "happiness", "excited": "happiness", "happines": "happiness",
           "angry": "anger", "sad": "sadness", "surprised": "surprise"}
Turn = tuple[str, str]


@dataclass
class Example:
    """Zero-based evidence turns mapped to the token positions of their spans."""

    dialogue: str
    turns: list[Turn]
    emotion: str = ""
    evidence: dict[int, set[int]] = field(default_factory=dict)
    latent: bool = False
    offsets: list[tuple[int, int, int]] = field(default_factory=list)


def tokens(text: str) -> list[re.Match]:
    """Keep character offsets so the interface can highlight original text."""
    return list(re.finditer(r"\w+(?:['’]\w+)*|[^\w\s]", text))


def parse(text: str) -> list[Turn]:
    """Validate the editable dialogue before running the models."""
    turns = []
    for line in text.strip().splitlines():
        speaker, _, message = line.partition(":")
        if not speaker.strip() or not message.strip():
            raise ValueError("Use one line per message, e.g. Alex: I got the job!")
        turns.append((speaker.strip(), message.strip()))
    if not 1 <= len(turns) <= 40 or len(text) > 5000:
        raise ValueError("Enter 1–40 messages using at most 5,000 characters.")
    return turns


def load(split: str) -> list[Example]:
    """Read gold spans. Flag latent markers and references to later turns."""
    raw = json.loads(Path(f"data/raw/dailydialog_{split}.json").read_text())
    examples = []
    for name, (dialogue,) in raw.items():
        history = []
        for row in dialogue:
            history.append((row["speaker"], row["utterance"]))
            label = row["emotion"]
            example = Example(name, history.copy(), ALIASES.get(label, label))
            indices = row.get("expanded emotion cause evidence", [])
            spans = row.get("expanded emotion cause span", [])
            for turn, span in zip(indices, spans, strict=True):
                if turn == "b":
                    example.latent = True
                    continue
                if turn > len(history):
                    continue
                text = history[turn - 1][1]
                span = span.strip().lower()
                start = text.lower().index(span)
                example.offsets.append((turn - 1, start, start + len(span)))
                positions = example.evidence.setdefault(turn - 1, set())
                for i, token in enumerate(tokens(text)):
                    if token.end() > start and token.start() < start + len(span):
                        positions.add(i)
            examples.append(example)
    return examples
