"""
main.py - Entry Point for DARP
================================
Differentiable Adaptive RAG Pipeline

Usage:
  Training:
    python main.py --mode train --corpus_dir medical_text_data --num_epochs 5 --batch_size 4

  Inference (chat):
    python main.py --mode inference --checkpoint_path checkpoints/darp_model.pt

  All hyperparameters can be set via command-line flags:
    --lr, --batch_size, --num_epochs, --embed_dim, --num_heads, etc.

  See: python main.py --help
"""

from config import parse_args
from trainer import DARPTrainer
from inference import run_inference


def main():
    # Parse CLI arguments → config + mode
    config, mode = parse_args()

    if mode == "train":
        print("\n" + "=" * 70)
        print("  DARP - Differentiable Adaptive RAG Pipeline")
        print("  Mode: TRAINING")
        print("=" * 70)
        print(f"  Corpus: {config.corpus_dir}")
        print(f"  Epochs: {config.num_epochs}")
        print(f"  Batch size: {config.batch_size}")
        print(f"  Learning rate: {config.lr}")
        print(f"  Device: {config.device}")
        print(f"  Checkpoint: {config.checkpoint_path}")
        print("=" * 70 + "\n")

        trainer = DARPTrainer(config)
        trainer.train(config.corpus_dir)

    elif mode == "inference":
        run_inference(config)

    else:
        print(f"Unknown mode: {mode}. Use 'train' or 'inference'.")


if __name__ == "__main__":
    main()
