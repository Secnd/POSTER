import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
sys.path.append(SRC_ROOT)

from data.poster_texts import SUPPORTED_DATASETS, load_texts_for_dataset  # noqa: E402
from models.threat_student import ThreatStudentModel  # noqa: E402
from training.openai_embedder import OpenAIEmbedder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train per-dataset threat model by distilling Ada embeddings with 6-layer MLP.")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "..", "data"))
    parser.add_argument("--max-samples-per-dataset", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-model", default="text-embedding-ada-002")
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=1536)
    parser.add_argument("--save-dir", default=os.path.join(PROJECT_ROOT, "artifacts", "threat_model"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    texts = load_texts_for_dataset(
        dataset_name=args.dataset,
        max_samples=args.max_samples_per_dataset,
        seed=args.seed,
        data_root=args.data_root,
    )
    print(f"Distillation dataset={args.dataset}, texts={len(texts)}")

    embedder = OpenAIEmbedder(model_name=args.embed_model, batch_size=args.embed_batch_size)
    teacher_emb = embedder.embed_texts(texts)
    teacher_emb = torch.from_numpy(teacher_emb)

    dataset = TensorDataset(teacher_emb, teacher_emb)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = ThreatStudentModel(
        input_dim=teacher_emb.shape[1],
        hidden_dim=args.hidden_dim,
        output_dim=teacher_emb.shape[1],
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for model_input, target in loader:
            model_input = model_input.to(args.device)
            target = target.to(args.device)

            pred = model(model_input)
            loss = F.mse_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * model_input.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"epoch={epoch + 1}/{args.epochs}, loss={avg_loss:.6f}")

    dataset_save_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(dataset_save_dir, exist_ok=True)
    save_path = os.path.join(dataset_save_dir, "threat_model.pt")
    torch.save(model.state_dict(), save_path)
    print(f"Saved threat model to {save_path}")


if __name__ == "__main__":
    main()
