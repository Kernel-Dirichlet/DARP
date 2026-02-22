"""
config.py - Configuration and Hyperparameters for DARP
======================================================
Centralized configuration for the Differentiable Adaptive RAG Pipeline.
All hyperparameters are defined here and can be overridden via CLI arguments.
"""

import argparse
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DARPConfig:
    """Master configuration for the Differentiable Adaptive RAG Pipeline."""

    # ──────────────────────────────────────────────
    # General
    # ──────────────────────────────────────────────
    seed: int = 42
    device: str = "cpu"  # will be set to "cuda" if available
    log_dir: str = "logs"
    log_file: str = "training.log"

    # ──────────────────────────────────────────────
    # Corpus
    # ──────────────────────────────────────────────
    corpus_dir: str = "corpus"  # directory containing .txt documents
    max_doc_length: int = 512  # max tokens per document

    # ──────────────────────────────────────────────
    # STAGE 1: Indexer
    # ──────────────────────────────────────────────
    embed_dim: int = 128  # dimension of document/query embeddings
    num_heads: int = 4  # multi-head attention heads in the indexer
    indexer_hidden_dim: int = 256  # hidden dim of indexer MLP layers
    chunk_size: int = 64  # maximum chunk size (tokens) for windowing
    num_tags_init: int = 10  # initial number of tag slots (grows dynamically)
    tag_embed_dim: int = 64  # dimension of tag embeddings

    # ──────────────────────────────────────────────
    # STAGE 2: Retriever
    # ──────────────────────────────────────────────
    retriever_hidden_dim: int = 256
    top_k: int = 5  # number of chunks to retrieve
    tag_top_k: int = 3  # number of tags to consider during retrieval

    # ──────────────────────────────────────────────
    # STAGE 3: Active Learning
    # ──────────────────────────────────────────────
    user_queries_per_iter: int = 5  # max times we query the user per training iteration
    uncertainty_threshold: float = 0.5  # threshold for selecting uncertain samples

    # ──────────────────────────────────────────────
    # STAGE 4: Reward Model
    # ──────────────────────────────────────────────
    reward_hidden_dim: int = 128
    reward_lr: float = 1e-3

    # ──────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────
    lr: float = 1e-3
    batch_size: int = 8
    num_epochs: int = 20
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # ──────────────────────────────────────────────
    # Ollama
    # ──────────────────────────────────────────────
    ollama_model: str = "gemma3:1b"  # model name for ollama calls
    ollama_host: str = "http://localhost:11434"

    # ──────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────
    checkpoint_path: str = "checkpoints/darp_model.pt"

    # ──────────────────────────────────────────────
    # Tokenizer (HuggingFace)
    # ──────────────────────────────────────────────
    tokenizer_name: str = "bert-base-uncased"


def parse_args() -> DARPConfig:
    """Parse command-line arguments and return a DARPConfig instance."""
    parser = argparse.ArgumentParser(
        description="DARP - Differentiable Adaptive RAG Pipeline"
    )

    # General
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device to use: 'cpu', 'cuda', or 'auto'")
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="Directory for log files")
    parser.add_argument("--log_file", type=str, default="training.log",
                        help="Name of the training log file")

    # Corpus
    parser.add_argument("--corpus_dir", type=str, default="corpus",
                        help="Directory containing .txt corpus documents")
    parser.add_argument("--max_doc_length", type=int, default=512,
                        help="Maximum token length per document")

    # Indexer (Stage 1)
    parser.add_argument("--embed_dim", type=int, default=128,
                        help="Embedding dimension for documents and queries")
    parser.add_argument("--num_heads", type=int, default=4,
                        help="Number of attention heads in the indexer MHA block")
    parser.add_argument("--indexer_hidden_dim", type=int, default=256,
                        help="Hidden dimension of the indexer MLP layers")
    parser.add_argument("--chunk_size", type=int, default=64,
                        help="Maximum chunk size (in tokens) for windowing")
    parser.add_argument("--num_tags_init", type=int, default=10,
                        help="Initial number of tag slots")
    parser.add_argument("--tag_embed_dim", type=int, default=64,
                        help="Dimension of tag embeddings")

    # Retriever (Stage 2)
    parser.add_argument("--retriever_hidden_dim", type=int, default=256,
                        help="Hidden dim for retriever models")
    parser.add_argument("--top_k", type=int, default=5,
                        help="Number of chunks to retrieve")
    parser.add_argument("--tag_top_k", type=int, default=3,
                        help="Number of tags to consider during retrieval")

    # Active Learning (Stage 3)
    parser.add_argument("--user_queries_per_iter", type=int, default=5,
                        help="Max user queries per training iteration")
    parser.add_argument("--uncertainty_threshold", type=float, default=0.5,
                        help="Uncertainty threshold for active learning selection")

    # Reward Model (Stage 4)
    parser.add_argument("--reward_hidden_dim", type=int, default=128,
                        help="Hidden dim for the reward model")
    parser.add_argument("--reward_lr", type=float, default=1e-3,
                        help="Learning rate for the reward model")

    # Training
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for the main pipeline")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=20,
                        help="Number of training epochs")
    parser.add_argument("--weight_decay", type=float, default=1e-5,
                        help="Weight decay for optimizer")
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="Gradient clipping max norm")

    # Ollama
    parser.add_argument("--ollama_model", type=str, default="gemma3:1b",
                        help="Ollama model name for generation tasks")
    parser.add_argument("--ollama_host", type=str, default="http://localhost:11434",
                        help="Ollama API host URL")

    # Inference
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/darp_model.pt",
                        help="Path to save/load model checkpoints")

    # Tokenizer
    parser.add_argument("--tokenizer_name", type=str, default="bert-base-uncased",
                        help="HuggingFace tokenizer name")

    # Mode
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "inference"],
                        help="Run mode: 'train' or 'inference'")

    args = parser.parse_args()

    # Build config from parsed args
    import torch
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    config = DARPConfig(
        seed=args.seed,
        device=device,
        log_dir=args.log_dir,
        log_file=args.log_file,
        corpus_dir=args.corpus_dir,
        max_doc_length=args.max_doc_length,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        indexer_hidden_dim=args.indexer_hidden_dim,
        chunk_size=args.chunk_size,
        num_tags_init=args.num_tags_init,
        tag_embed_dim=args.tag_embed_dim,
        retriever_hidden_dim=args.retriever_hidden_dim,
        top_k=args.top_k,
        tag_top_k=args.tag_top_k,
        user_queries_per_iter=args.user_queries_per_iter,
        uncertainty_threshold=args.uncertainty_threshold,
        reward_hidden_dim=args.reward_hidden_dim,
        reward_lr=args.reward_lr,
        lr=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ollama_model=args.ollama_model,
        ollama_host=args.ollama_host,
        checkpoint_path=args.checkpoint_path,
        tokenizer_name=args.tokenizer_name,
    )

    # Ensure directories exist
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.checkpoint_path) or "checkpoints", exist_ok=True)

    return config, args.mode
