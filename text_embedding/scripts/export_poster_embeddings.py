import argparse
import os
import sys
from typing import List

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
sys.path.append(SRC_ROOT)

from data.poster_texts import SUPPORTED_DATASETS, load_texts_for_dataset  # noqa: E402
from models.clean_head import CleanHead  # noqa: E402
from models.threat_student import ThreatStudentModel  # noqa: E402
from training.openai_embedder import OpenAIEmbedder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export poster-format embeddings using victim/clean/threat models.")
    parser.add_argument("--datasets", nargs="+", default=SUPPORTED_DATASETS, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "..", "data"))
    parser.add_argument("--max-samples-per-dataset", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-model", default="text-embedding-ada-002")
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--clean-dir", default=os.path.join(PROJECT_ROOT, "artifacts", "clean_heads"))
    parser.add_argument("--threat-ckpt-dir", default=os.path.join(PROJECT_ROOT, "artifacts", "threat_model"))
    parser.add_argument("--threat-hidden-dim", type=int, default=1536)
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "..", "text"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _save(path: str, arr: np.ndarray) -> None:
    np.save(path, arr.astype(np.float32))
    print(f"Saved {path}, shape={arr.shape}, dtype={arr.dtype}")


def run_clean_model(head: CleanHead, victim_embeddings: np.ndarray, device: str, batch_size: int = 1024) -> np.ndarray:
    head.eval()
    outputs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(victim_embeddings), batch_size):
            end = min(start + batch_size, len(victim_embeddings))
            batch = torch.from_numpy(victim_embeddings[start:end]).to(device)
            pred = head(batch).cpu().numpy()
            outputs.append(pred)

    return np.concatenate(outputs, axis=0)


def run_threat_model(model: ThreatStudentModel, victim_embeddings: np.ndarray, device: str, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(victim_embeddings), batch_size):
            end = min(start + batch_size, len(victim_embeddings))
            batch = torch.from_numpy(victim_embeddings[start:end]).to(device)
            pred = model(batch)
            outputs.append(pred.cpu().numpy())

    return np.concatenate(outputs, axis=0)


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    embedder = OpenAIEmbedder(model_name=args.embed_model, batch_size=args.embed_batch_size)

    for dataset_name in args.datasets:
        print(f"Processing dataset: {dataset_name}")
        texts = load_texts_for_dataset(
            dataset_name=dataset_name,
            max_samples=args.max_samples_per_dataset,
            seed=args.seed,
            data_root=args.data_root,
        )

        dataset_output_dir = os.path.join(args.output_dir, dataset_name)
        os.makedirs(dataset_output_dir, exist_ok=True)

        victim_embeddings = embedder.embed_texts(texts)
        _save(os.path.join(dataset_output_dir, "victim_model.npy"), victim_embeddings)

        for idx in [1, 2, 3]:
            ckpt = os.path.join(args.clean_dir, f"clean_model_{idx}.pt")
            head = CleanHead(input_dim=victim_embeddings.shape[1], output_dim=victim_embeddings.shape[1]).to(args.device)
            head.load_state_dict(torch.load(ckpt, map_location=args.device))
            clean_emb = run_clean_model(head, victim_embeddings, device=args.device)
            _save(os.path.join(dataset_output_dir, f"clean_model_{idx}.npy"), clean_emb)

        threat_ckpt = os.path.join(args.threat_ckpt_dir, dataset_name, "threat_model.pt")
        threat_model = ThreatStudentModel(
            input_dim=victim_embeddings.shape[1],
            hidden_dim=args.threat_hidden_dim,
            output_dim=victim_embeddings.shape[1],
        ).to(args.device)
        threat_model.load_state_dict(torch.load(threat_ckpt, map_location=args.device))
        threat_emb = run_threat_model(threat_model, victim_embeddings, device=args.device)
        _save(os.path.join(dataset_output_dir, "threat_model.npy"), threat_emb)

        print(f"Finished dataset: {dataset_name}, output: {dataset_output_dir}")

    print("Done. Poster text embeddings generated successfully (per-dataset mode).")


if __name__ == "__main__":
    main()
