import csv
import json
import os
from typing import List

from datasets import load_dataset


SUPPORTED_DATASETS = ["sst2", "mind", "ag_news", "enron_spam"]
TEXT_KEYS = ["text", "sentence", "content", "message", "title", "abstract", "description", "subject"]


def _extract_text(example: dict) -> str:
    parts = []
    for key in TEXT_KEYS:
        if key in example and example[key]:
            parts.append(str(example[key]))
    if parts:
        return " ".join(parts)
    for value in example.values():
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _read_txt(file_path: str) -> List[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _read_jsonl(file_path: str) -> List[str]:
    texts = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = _extract_text(obj)
            if text.strip():
                texts.append(text.strip())
    return texts


def _read_json(file_path: str) -> List[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    texts: List[str] = []
    if isinstance(obj, list):
        for row in obj:
            if isinstance(row, dict):
                text = _extract_text(row)
                if text.strip():
                    texts.append(text.strip())
            elif isinstance(row, str) and row.strip():
                texts.append(row.strip())
    elif isinstance(obj, dict):
        for key in ["data", "records", "items"]:
            if key in obj and isinstance(obj[key], list):
                for row in obj[key]:
                    if isinstance(row, dict):
                        text = _extract_text(row)
                        if text.strip():
                            texts.append(text.strip())
                break

    return texts


def _read_csv(file_path: str) -> List[str]:
    texts: List[str] = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = _extract_text(row)
            if text.strip():
                texts.append(text.strip())
    return texts


def _read_parquet_with_hf(file_path: str) -> List[str]:
    ds = load_dataset("parquet", data_files=file_path, split="train")
    texts: List[str] = []
    for row in ds:
        text = _extract_text(row)
        if text.strip():
            texts.append(text.strip())
    return texts


def _load_texts_from_file(file_path: str) -> List[str]:
    lower = file_path.lower()
    if lower.endswith(".txt"):
        return _read_txt(file_path)
    if lower.endswith(".jsonl"):
        return _read_jsonl(file_path)
    if lower.endswith(".json"):
        return _read_json(file_path)
    if lower.endswith(".csv"):
        return _read_csv(file_path)
    if lower.endswith(".parquet"):
        return _read_parquet_with_hf(file_path)
    return []


def load_texts_for_dataset(dataset_name: str, max_samples: int, seed: int, data_root: str) -> List[str]:
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    dataset_dir = os.path.join(data_root, dataset_name)
    if not os.path.isdir(dataset_dir):
        raise RuntimeError(
            f"Dataset folder not found: {dataset_dir}. "
            f"Expected path like data/{dataset_name}/"
        )

    texts: List[str] = []
    for name in sorted(os.listdir(dataset_dir)):
        file_path = os.path.join(dataset_dir, name)
        if not os.path.isfile(file_path):
            continue
        texts.extend(_load_texts_from_file(file_path))

    texts = [x.strip() for x in texts if isinstance(x, str) and x.strip()]
    if not texts:
        raise RuntimeError(
            f"No valid texts found in {dataset_dir}. "
            "Supported file types: .txt, .csv, .json, .jsonl, .parquet"
        )

    if max_samples > 0 and len(texts) > max_samples:
        import random

        rng = random.Random(seed)
        rng.shuffle(texts)
        texts = texts[:max_samples]

    print(f"Loaded {len(texts)} texts from {dataset_name} ({dataset_dir})")
    return texts
