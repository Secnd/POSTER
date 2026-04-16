import random
from typing import Dict, List, Tuple

from datasets import load_dataset


LABEL_MAP = {
    "entailment": 1.0,
    "neutral": 0.0,
    "contradiction": -1.0,
}


def _pick_text(example: dict, keys: List[str]) -> str:
    for key in keys:
        if key in example and example[key]:
            return str(example[key])
    return ""


def load_all_nli_pairs(max_pairs: int = 120000, seed: int = 42) -> List[Tuple[str, str, float]]:
    ds = load_dataset("sentence-transformers/all-nli", "pair-class", split="train")
    rows = list(ds)
    random.Random(seed).shuffle(rows)

    pairs: List[Tuple[str, str, float]] = []
    for row in rows:
        s1 = _pick_text(row, ["sentence1", "premise", "anchor"])
        s2 = _pick_text(row, ["sentence2", "hypothesis", "positive"])

        raw_label = row.get("label")
        if isinstance(raw_label, str):
            y = LABEL_MAP.get(raw_label.lower(), 0.0)
        elif isinstance(raw_label, (int, float)):
            # Common mapping: 0 contradiction, 1 entailment, 2 neutral.
            if int(raw_label) == 0:
                y = -1.0
            elif int(raw_label) == 1:
                y = 1.0
            else:
                y = 0.0
        else:
            y = 0.0

        if s1 and s2:
            pairs.append((s1, s2, y))
        if len(pairs) >= max_pairs:
            break

    return pairs


def build_sentence_index(pairs: List[Tuple[str, str, float]]) -> Tuple[List[str], Dict[str, int]]:
    unique = []
    index: Dict[str, int] = {}
    for s1, s2, _ in pairs:
        if s1 not in index:
            index[s1] = len(unique)
            unique.append(s1)
        if s2 not in index:
            index[s2] = len(unique)
            unique.append(s2)
    return unique, index
