import argparse
import os
import subprocess
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run clean training, threat distillation, and export per-dataset poster embedding files in one command."
    )

    parser.add_argument("--embed-model", default="text-embedding-ada-002")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--clean-max-pairs", type=int, default=50000)
    parser.add_argument("--clean-batch-size", type=int, default=256)
    parser.add_argument("--clean-epochs", type=int, default=2)
    parser.add_argument("--clean-margin", type=float, default=0.2)

    parser.add_argument("--threat-batch-size", type=int, default=32)
    parser.add_argument("--threat-epochs", type=int, default=1)
    parser.add_argument("--threat-hidden-dim", type=int, default=1536)

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["sst2", "mind", "ag_news", "enron_spam"],
        choices=["sst2", "mind", "ag_news", "enron_spam"],
    )
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "..", "data"))
    parser.add_argument("--max-samples-per-dataset", type=int, default=3000)
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "..", "text"))

    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    return parser.parse_args()


def run_step(step_name: str, cmd: list[str]) -> None:
    print("=" * 80)
    print(f"[{step_name}] Running: {' '.join(cmd)}")
    print("=" * 80)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Step failed: {step_name}, return code: {result.returncode}")


def main() -> None:
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Please set it before running this script.")

    clean_script = os.path.join(SCRIPTS_DIR, "train_clean_models.py")
    threat_script = os.path.join(SCRIPTS_DIR, "train_threat_model.py")
    export_script = os.path.join(SCRIPTS_DIR, "export_poster_embeddings.py")

    clean_cmd = [
        sys.executable,
        clean_script,
        "--max-pairs",
        str(args.clean_max_pairs),
        "--batch-size",
        str(args.clean_batch_size),
        "--epochs",
        str(args.clean_epochs),
        "--margin",
        str(args.clean_margin),
        "--seed",
        str(args.seed),
        "--embed-model",
        args.embed_model,
        "--embed-batch-size",
        str(args.embed_batch_size),
        "--device",
        device,
    ]

    export_cmd = [
        sys.executable,
        export_script,
        "--datasets",
        *args.datasets,
        "--data-root",
        args.data_root,
        "--max-samples-per-dataset",
        str(args.max_samples_per_dataset),
        "--seed",
        str(args.seed),
        "--embed-model",
        args.embed_model,
        "--embed-batch-size",
        str(args.embed_batch_size),
        "--threat-hidden-dim",
        str(args.threat_hidden_dim),
        "--output-dir",
        args.output_dir,
        "--device",
        device,
    ]

    run_step("Train clean models", clean_cmd)

    for dataset_name in args.datasets:
        threat_cmd = [
            sys.executable,
            threat_script,
            "--dataset",
            dataset_name,
            "--data-root",
            args.data_root,
            "--max-samples-per-dataset",
            str(args.max_samples_per_dataset),
            "--batch-size",
            str(args.threat_batch_size),
            "--epochs",
            str(args.threat_epochs),
            "--seed",
            str(args.seed),
            "--embed-model",
            args.embed_model,
            "--embed-batch-size",
            str(args.embed_batch_size),
            "--hidden-dim",
            str(args.threat_hidden_dim),
            "--device",
            device,
        ]
        run_step(f"Train threat model [{dataset_name}]", threat_cmd)

    run_step("Export poster embeddings", export_cmd)

    print("All done. Generated dataset folders:")
    for dataset_name in args.datasets:
        print(f"- {os.path.join(args.output_dir, dataset_name)}")


if __name__ == "__main__":
    main()
