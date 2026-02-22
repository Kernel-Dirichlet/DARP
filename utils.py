"""
utils.py - Utility Functions for DARP
=====================================
Contains helper functions for:
  - Corpus loading and parsing
  - Tokenization and tensor conversions
  - Differentiable soft-indexing operations
  - Active learning user interface
  - Ollama API wrappers
  - Logging setup
"""

import os
import re
import logging
import json
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
import numpy as np


# ═══════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════

def setup_logger(log_dir: str, log_file: str, name: str = "DARP") -> logging.Logger:
    """Create and configure a logger that writes to both console and file."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # File handler - detailed
    fh = logging.FileHandler(os.path.join(log_dir, log_file), mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))

    # Console handler - info level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)-8s | %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ═══════════════════════════════════════════════════════════════════
# CORPUS LOADING
# ═══════════════════════════════════════════════════════════════════

def load_corpus_from_file(filepath: str) -> List[Dict[str, str]]:
    """
    Load a corpus from a single text file.

    Supports two formats:
      1) Medical-text style: entries separated by lines starting with a digit + tab.
         Each entry has text content and optionally a category number prefix.
      2) Plain text files: each non-empty paragraph becomes a document.

    Returns a list of dicts with keys: 'text', 'source', 'doc_id'
    """
    documents = []

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Try medical_text_data format: lines starting with digit\ttext
    # Split on pattern: newline followed by digit(s) and a tab
    parts = re.split(r'\n(\d+)\t', content)

    if len(parts) > 1:
        # First part is the first document (no leading number)
        first_text = parts[0].strip()
        if first_text:
            documents.append({
                "text": first_text,
                "source": os.path.basename(filepath),
                "doc_id": 0,
            })

        # Remaining parts alternate: category_number, text, category_number, text, ...
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                text = parts[i + 1].strip()
                if text:
                    documents.append({
                        "text": text,
                        "source": os.path.basename(filepath),
                        "doc_id": len(documents),
                    })
    else:
        # Plain text: split by double newlines (paragraphs)
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for idx, para in enumerate(paragraphs):
            documents.append({
                "text": para,
                "source": os.path.basename(filepath),
                "doc_id": idx,
            })

    return documents


def load_corpus_from_directory(corpus_dir: str) -> List[Dict[str, str]]:
    """
    Load all documents from a directory.
    Supports .txt files and the medical_text_data format.
    """
    documents = []

    if not os.path.exists(corpus_dir):
        # If corpus_dir doesn't exist, check for a single file with that name
        if os.path.isfile(corpus_dir):
            return load_corpus_from_file(corpus_dir)
        return documents

    if os.path.isfile(corpus_dir):
        return load_corpus_from_file(corpus_dir)

    for fname in sorted(os.listdir(corpus_dir)):
        fpath = os.path.join(corpus_dir, fname)
        if os.path.isfile(fpath):
            docs = load_corpus_from_file(fpath)
            # Renumber doc_ids globally
            for doc in docs:
                doc["doc_id"] = len(documents)
                documents.append(doc)

    return documents


def load_corpus(path: str) -> List[Dict[str, str]]:
    """
    Universal corpus loader. Accepts a file path or directory path.
    """
    if os.path.isfile(path):
        return load_corpus_from_file(path)
    elif os.path.isdir(path):
        return load_corpus_from_directory(path)
    else:
        raise FileNotFoundError(f"Corpus path not found: {path}")


# ═══════════════════════════════════════════════════════════════════
# TOKENIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════

def get_tokenizer(tokenizer_name: str):
    """Load a HuggingFace tokenizer."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    return tokenizer


def tokenize_documents(
    documents: List[Dict[str, str]],
    tokenizer,
    max_length: int = 512,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """
    Tokenize a list of document dicts into padded tensors.

    Returns:
        dict with 'input_ids', 'attention_mask' as tensors of shape (num_docs, max_length)
    """
    texts = [doc["text"] for doc in documents]
    encoding = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": encoding["input_ids"].to(device),
        "attention_mask": encoding["attention_mask"].to(device),
    }


def tokens_to_text(token_ids: torch.Tensor, tokenizer) -> str:
    """Convert token IDs back to text string."""
    return tokenizer.decode(token_ids, skip_special_tokens=True)


# ═══════════════════════════════════════════════════════════════════
# DIFFERENTIABLE SOFT INDEXING
# ═══════════════════════════════════════════════════════════════════

def soft_window_extract(
    token_embeddings: torch.Tensor,
    start_probs: torch.Tensor,
    end_probs: torch.Tensor,
) -> torch.Tensor:
    """
    STAGE 1 - Differentiable window extraction using soft attention.

    Instead of hard-slicing a document with integer indices (which is
    non-differentiable), we use probability distributions over start
    and end positions to create a soft mask.

    Args:
        token_embeddings: (batch, seq_len, embed_dim) - token-level embeddings
        start_probs: (batch, seq_len) - softmax distribution over start positions
        end_probs: (batch, seq_len) - softmax distribution over end positions

    Returns:
        weighted_embeddings: (batch, embed_dim) - soft-extracted chunk embedding
    """
    batch_size, seq_len, embed_dim = token_embeddings.shape

    # Create position indices
    positions = torch.arange(seq_len, device=token_embeddings.device).float()  # (seq_len,)

    # Expected start and end positions
    # start_probs, end_probs: (batch, seq_len)
    expected_start = (start_probs * positions.unsqueeze(0)).sum(dim=-1, keepdim=True)  # (batch, 1)
    expected_end = (end_probs * positions.unsqueeze(0)).sum(dim=-1, keepdim=True)  # (batch, 1)

    # Create a soft window mask: positions between expected start and end get higher weight
    # Using sigmoid to create smooth transitions
    positions_expanded = positions.unsqueeze(0).expand(batch_size, -1)  # (batch, seq_len)
    temperature = 1.0

    # Soft mask: high when position >= start AND position <= end
    mask_start = torch.sigmoid((positions_expanded - expected_start) / temperature)
    mask_end = torch.sigmoid((expected_end - positions_expanded) / temperature)
    window_mask = mask_start * mask_end  # (batch, seq_len)

    # Normalize the mask
    window_mask = window_mask / (window_mask.sum(dim=-1, keepdim=True) + 1e-8)

    # Apply mask to get weighted embedding
    weighted = (token_embeddings * window_mask.unsqueeze(-1)).sum(dim=1)  # (batch, embed_dim)

    return weighted


def compute_soft_topk(scores: torch.Tensor, k: int, temperature: float = 1.0) -> torch.Tensor:
    """
    STAGE 2 - Differentiable approximation of top-k selection.

    Instead of hard top-k (non-differentiable), we use temperature-scaled
    softmax to approximate the selection.

    Args:
        scores: (batch, num_items) - relevance scores
        k: number of items to softly select
        temperature: lower = sharper selection (closer to hard top-k)

    Returns:
        weights: (batch, num_items) - soft selection weights
    """
    # Scale by temperature and apply softmax
    weights = F.softmax(scores / temperature, dim=-1)
    return weights


# ═══════════════════════════════════════════════════════════════════
# OLLAMA API WRAPPERS
# ═══════════════════════════════════════════════════════════════════

def ollama_generate(prompt: str, model: str = "llama3", host: str = "http://localhost:11434") -> str:
    """
    Generate text using Ollama API.
    Used in:
      - STAGE 1: generating new tags when "new_tag" is selected
      - STAGE 2: generating synthetic queries for training
      - Inference: generating answers to user queries
    """
    try:
        import ollama as ollama_lib
        client = ollama_lib.Client(host=host)
        response = client.generate(model=model, prompt=prompt)
        return response["response"].strip()
    except Exception as e:
        # Fallback: return a placeholder if Ollama is not available
        return f"[Ollama unavailable: {e}] Placeholder response for: {prompt[:50]}..."


def generate_synthetic_query(chunk_text: str, model: str = "llama3", host: str = "http://localhost:11434") -> str:
    """
    STAGE 2 - Generate a plausible query that would retrieve the given chunk.
    Used during training to create (query, relevant_chunk) pairs.
    """
    prompt = (
        f"Given the following document passage, generate a single natural language question "
        f"that this passage would answer. Only output the question, nothing else.\n\n"
        f"Passage: {chunk_text[:500]}\n\nQuestion:"
    )
    return ollama_generate(prompt, model=model, host=host)


def generate_new_tag(chunk_text: str, existing_tags: List[str], model: str = "llama3", host: str = "http://localhost:11434") -> str:
    """
    STAGE 1 - Generate a new categorical tag for a document chunk.
    Called when the tag model selects "new_tag".
    """
    existing = ", ".join(existing_tags) if existing_tags else "none yet"
    prompt = (
        f"Given the following document passage and existing tags, "
        f"propose a single short categorical tag (1-3 words) for this passage. "
        f"The tag should describe the type of information. "
        f"Existing tags: [{existing}]\n\n"
        f"Passage: {chunk_text[:500]}\n\nNew tag:"
    )
    tag = ollama_generate(prompt, model=model, host=host)
    # Clean up: take first line, lowercase, strip
    tag = tag.split("\n")[0].strip().lower()
    return tag if tag else "general"


def generate_rag_answer(query: str, chunks: List[str], model: str = "llama3", host: str = "http://localhost:11434") -> str:
    """
    Inference - Generate an answer to a user query using retrieved chunks as context.
    This is the final step in the RAG pipeline at inference time.
    """
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        f"Answer the following question based on the provided context. "
        f"If the context doesn't contain enough information, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\nAnswer:"
    )
    return ollama_generate(prompt, model=model, host=host)


# ═══════════════════════════════════════════════════════════════════
# ACTIVE LEARNING USER INTERFACE (STAGE 3)
# ═══════════════════════════════════════════════════════════════════

def display_chunk_for_review(query: str, chunk_text: str, chunk_idx: int) -> None:
    """Display a query-chunk pair for user evaluation."""
    print("\n" + "=" * 70)
    print(f"  ACTIVE LEARNING - Relevance Evaluation (Chunk #{chunk_idx})")
    print("=" * 70)
    print(f"\n  Query: {query}")
    print(f"\n  Retrieved Chunk:\n  {chunk_text[:300]}{'...' if len(chunk_text) > 300 else ''}")
    print("\n" + "-" * 70)


def get_user_relevance_score(query: str, chunk_text: str, chunk_idx: int) -> float:
    """
    STAGE 3 - Query user for a relevance score.

    Presents the query and chunk to the user and asks for a relevance
    rating on a scale of 0.0 to 1.0.

    Returns:
        float: relevance score between 0.0 and 1.0
    """
    display_chunk_for_review(query, chunk_text, chunk_idx)

    while True:
        try:
            score_str = input("  Rate relevance (0.0 = irrelevant, 1.0 = perfect) > ").strip()
            score = float(score_str)
            if 0.0 <= score <= 1.0:
                return score
            print("  Please enter a value between 0.0 and 1.0.")
        except ValueError:
            print("  Invalid input. Please enter a number between 0.0 and 1.0.")
        except (EOFError, KeyboardInterrupt):
            print("\n  Skipping... defaulting to 0.5")
            return 0.5


def select_uncertain_samples(
    predictions: torch.Tensor,
    labeled_mask: torch.Tensor,
    num_to_select: int,
    threshold: float = 0.5,
) -> torch.Tensor:
    """
    STAGE 3 - Active learning sample selection.

    Selects samples where the reward model is most uncertain
    (predictions closest to the threshold) among unlabeled samples.

    Args:
        predictions: (N,) reward model predictions
        labeled_mask: (N,) boolean mask, True if already labeled
        num_to_select: how many samples to select for labeling
        threshold: the uncertainty midpoint

    Returns:
        indices: (num_to_select,) indices of selected samples
    """
    # Compute uncertainty as closeness to threshold
    uncertainty = torch.abs(predictions - threshold)

    # Only consider unlabeled samples
    uncertainty[labeled_mask] = float("inf")  # exclude already-labeled

    # Select the most uncertain (lowest distance to threshold)
    num_available = (~labeled_mask).sum().item()
    num_to_select = min(num_to_select, num_available)

    if num_to_select == 0:
        return torch.tensor([], dtype=torch.long)

    _, indices = torch.topk(uncertainty, num_to_select, largest=False)
    return indices


# ═══════════════════════════════════════════════════════════════════
# TENSOR UTILITIES
# ═══════════════════════════════════════════════════════════════════

def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Compute cosine similarity between all pairs.

    Args:
        a: (N, D) tensor
        b: (M, D) tensor

    Returns:
        sim: (N, M) cosine similarity matrix
    """
    a_norm = F.normalize(a, p=2, dim=-1)
    b_norm = F.normalize(b, p=2, dim=-1)
    return torch.mm(a_norm, b_norm.t())


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(data: dict, device: str) -> dict:
    """Move all tensors in a dict to the specified device."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}
