import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
sys.path.append(SRC_ROOT)

from data.nli_loader import build_sentence_index, load_all_nli_pairs  # noqa: E402
from models.clean_head import CleanHead  # noqa: E402
from training.openai_embedder import OpenAIEmbedder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train three clean heads with triplet contrastive loss.")
    parser.add_argument("--lr-config", default=os.path.join(PROJECT_ROOT, "configs", "clean_lrs.json"))
    parser.add_argument("--max-pairs", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-model", default="text-embedding-ada-002")
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--save-dir", default=os.path.join(PROJECT_ROOT, "artifacts", "clean_heads"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_triplet_tensors(
    pairs: List[Tuple[str, str, float]],
    sentence_index: Dict[str, int],
    sentence_embeddings: np.ndarray,
    seed: int,
):
    pos_by_anchor: Dict[str, List[str]] = {}
    neg_by_anchor: Dict[str, List[str]] = {}

    for s1, s2, label in pairs:
        if label > 0:
            pos_by_anchor.setdefault(s1, []).append(s2)
        elif label <= 0:
            neg_by_anchor.setdefault(s1, []).append(s2)

    rng = random.Random(seed)
    anchors = []
    positives = []
    negatives = []

    for anchor, pos_list in pos_by_anchor.items():
        neg_list = neg_by_anchor.get(anchor, [])
        if not pos_list or not neg_list:
            continue

        for pos in pos_list:
            neg = rng.choice(neg_list)
            anchors.append(sentence_index[anchor])
            positives.append(sentence_index[pos])
            negatives.append(sentence_index[neg])

    if len(anchors) == 0:
        raise RuntimeError("No valid triplets were constructed. Increase --max-pairs or check label mapping.")

    anchor_emb = sentence_embeddings[np.asarray(anchors)]
    pos_emb = sentence_embeddings[np.asarray(positives)]
    neg_emb = sentence_embeddings[np.asarray(negatives)]
    return anchor_emb, pos_emb, neg_emb


def train_one_model(
    model_name: str,
    lr: float,
    anchor_emb: np.ndarray,
    pos_emb: np.ndarray,
    neg_emb: np.ndarray,
    batch_size: int,
    epochs: int,
    margin: float,
    device: str,
    save_dir: str,
):
    os.makedirs(save_dir, exist_ok=True)
    model = CleanHead(input_dim=anchor_emb.shape[1], output_dim=anchor_emb.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dataset = TensorDataset(
        torch.from_numpy(anchor_emb),
        torch.from_numpy(pos_emb),
        torch.from_numpy(neg_emb),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for anchor, positive, negative in loader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            z_anchor = F.normalize(model(anchor), p=2, dim=1)
            z_pos = F.normalize(model(positive), p=2, dim=1)
            z_neg = F.normalize(model(negative), p=2, dim=1)

            loss = F.triplet_margin_loss(
                z_anchor,
                z_pos,
                z_neg,
                margin=margin,
                p=2,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * anchor.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"[{model_name}] epoch={epoch + 1}/{epochs}, lr={lr}, loss={avg_loss:.6f}")

    ckpt_path = os.path.join(save_dir, f"{model_name}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved clean head to {ckpt_path}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with open(args.lr_config, "r", encoding="utf-8") as f:
        lr_config = json.load(f)

    pairs = load_all_nli_pairs(max_pairs=args.max_pairs, seed=args.seed)
    print(f"Loaded {len(pairs)} NLI pairs")

    unique_sentences, sent_index = build_sentence_index(pairs)
    print(f"Unique sentences for embedding: {len(unique_sentences)}")

    embedder = OpenAIEmbedder(model_name=args.embed_model, batch_size=args.embed_batch_size)
    sentence_embeddings = embedder.embed_texts(unique_sentences)
    print(f"Sentence embedding shape: {sentence_embeddings.shape}")

    anchor_emb, pos_emb, neg_emb = build_triplet_tensors(
        pairs,
        sent_index,
        sentence_embeddings,
        seed=args.seed,
    )
    print(f"Constructed triplets: {anchor_emb.shape[0]}")

    for model_name in ["clean_model_1", "clean_model_2", "clean_model_3"]:
        lr = float(lr_config[model_name])
        train_one_model(
            model_name=model_name,
            lr=lr,
            anchor_emb=anchor_emb,
            pos_emb=pos_emb,
            neg_emb=neg_emb,
            batch_size=args.batch_size,
            epochs=args.epochs,
            margin=args.margin,
            device=args.device,
            save_dir=args.save_dir,
        )


if __name__ == "__main__":
    main()
