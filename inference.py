"""
inference.py - Chat-based RAG Interface for DARP
=================================================
Provides an interactive chat interface where users can query the
trained DARP model, just like a regular RAG system at inference time.

Pipeline at inference:
  1. User types a query
  2. Query is tokenized and embedded
  3. STAGE 2 (Retriever): finds relevant tags → retrieves top-k chunks
  4. Retrieved chunks are displayed to the user
  5. Ollama generates an answer using the retrieved context
"""

import os
import torch
import torch.nn.functional as F
from typing import List, Dict, Optional

from config import DARPConfig
from models import DARPipeline
from utils import (
    setup_logger,
    get_tokenizer,
    tokenize_documents,
    load_corpus,
    generate_rag_answer,
    cosine_similarity_matrix,
    set_seed,
)


class DARPInference:
    """
    Interactive inference engine for the trained DARP model.

    Loads a checkpoint and provides a chat-like interface where:
      - User enters natural language queries
      - System retrieves relevant document chunks using the trained pipeline
      - Ollama generates an answer from the retrieved context
    """

    def __init__(self, config: DARPConfig):
        self.config = config
        self.device = config.device

        self.logger = setup_logger(config.log_dir, "inference.log", name="DARP-Inference")
        self.logger.info("Initializing DARP Inference Engine...")

        set_seed(config.seed)

        # Load tokenizer
        self.tokenizer = get_tokenizer(config.tokenizer_name)
        vocab_size = self.tokenizer.vocab_size

        # Initialize model
        self.model = DARPipeline(config).to(self.device)
        self.model.set_vocab_size(vocab_size)
        self.model.token_embedder = self.model.token_embedder.to(self.device)
        self.model.eval()

        # Load checkpoint
        self._load_checkpoint(config.checkpoint_path)

        self.logger.info("DARP Inference Engine ready.")

    def _load_checkpoint(self, path: str):
        """Load a trained model checkpoint."""
        if not os.path.exists(path):
            self.logger.error(f"Checkpoint not found: {path}")
            print(f"\n  ERROR: No trained model found at '{path}'.")
            print(f"  Please train the model first: python main.py --mode train --corpus_dir <path>")
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        self.logger.info(f"Loading checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Restore tag names
        if "tag_names" in checkpoint:
            tag_names = checkpoint["tag_names"]
            current_num = self.model.tag_model.num_tags
            needed_num = len(tag_names)
            if needed_num > current_num:
                for _ in range(needed_num - current_num):
                    self.model.tag_model.add_tag("placeholder", device=self.device)
            self.model.tag_model.tag_names = tag_names

        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        # Restore indexed data
        if "indexed_embeddings" in checkpoint:
            self.model.indexed_embeddings = checkpoint["indexed_embeddings"].to(self.device)
            self.model.indexed_tags = checkpoint["indexed_tags"].to(self.device)
            self.model.indexed_texts = checkpoint["indexed_texts"]
            self.logger.info(
                f"  Loaded index: {self.model.indexed_embeddings.shape[0]} chunks, "
                f"{self.model.tag_model.num_tags} tags"
            )
        else:
            self.logger.warning("  No indexed data found in checkpoint!")

    def retrieve_chunks(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve relevant chunks for a query using the trained pipeline.

        Args:
            query: natural language query string
            top_k: number of chunks to retrieve (defaults to config.top_k)

        Returns:
            list of dicts with 'text', 'score', 'tag', 'rank'
        """
        if top_k is None:
            top_k = self.config.top_k

        if self.model.indexed_embeddings is None:
            self.logger.error("No indexed documents available!")
            return []

        # Tokenize query
        encoding = self.tokenizer(
            [query],
            padding="max_length",
            truncation=True,
            max_length=self.config.max_doc_length,
            return_tensors="pt",
        )
        query_ids = encoding["input_ids"].to(self.device)
        query_mask = encoding["attention_mask"].to(self.device)

        # Retrieve
        with torch.no_grad():
            retrieval_outputs = self.model.retrieve(
                query_ids,
                query_mask,
                self.model.indexed_embeddings,
                self.model.indexed_tags,
            )

        scores = retrieval_outputs["retrieval_scores"].squeeze(0)  # (num_chunks,)
        tag_scores = retrieval_outputs["tag_scores"].squeeze(0)    # (num_tags,)

        # Get top-k chunks
        top_scores, top_indices = torch.topk(scores, min(top_k, scores.shape[0]))

        # Get predicted tags for the query
        top_tag_indices = torch.topk(tag_scores, min(3, tag_scores.shape[0])).indices
        query_tags = [
            self.model.tag_model.get_tag_name(idx.item())
            for idx in top_tag_indices
        ]

        results = []
        for rank, (score, idx) in enumerate(zip(top_scores, top_indices)):
            idx = idx.item()
            chunk_tag_idx = self.model.indexed_tags[idx].argmax().item()
            chunk_tag = self.model.tag_model.get_tag_name(chunk_tag_idx)

            results.append({
                "text": self.model.indexed_texts[idx],
                "score": score.item(),
                "tag": chunk_tag,
                "rank": rank + 1,
                "doc_idx": idx,
            })

        self.logger.info(f"Query: '{query[:60]}...' → Retrieved {len(results)} chunks")
        self.logger.info(f"  Query tags: {query_tags}")
        for r in results:
            self.logger.debug(f"  Rank {r['rank']}: score={r['score']:.4f}, tag={r['tag']}")

        return results

    def generate_answer(self, query: str, chunks: List[Dict]) -> str:
        """
        Generate an answer using Ollama with retrieved chunks as context.

        Args:
            query: the user's question
            chunks: list of retrieved chunk dicts

        Returns:
            answer: generated answer string
        """
        chunk_texts = [c["text"] for c in chunks]
        answer = generate_rag_answer(
            query,
            chunk_texts,
            model=self.config.ollama_model,
            host=self.config.ollama_host,
        )
        return answer

    def chat(self):
        """
        Interactive chat loop. User enters queries, system retrieves
        relevant chunks and generates answers.
        """
        print("\n" + "=" * 70)
        print("  DARP - Differentiable Adaptive RAG Pipeline")
        print("  Interactive Chat Interface")
        print("=" * 70)
        print(f"\n  Model loaded with {len(self.model.indexed_texts)} indexed documents")
        print(f"  Tags: {[t for t in self.model.tag_model.tag_names if t != 'unassigned' and t != 'new_tag']}")
        print(f"\n  Type your question and press Enter. Type 'quit' or 'exit' to stop.")
        print(f"  Type 'tags' to see all tags. Type 'top N' to set number of results.\n")

        top_k = self.config.top_k

        while True:
            try:
                query = input("\n  You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\n  Goodbye!")
                break

            if not query:
                continue

            if query.lower() in ("quit", "exit", "q"):
                print("\n  Goodbye!")
                break

            if query.lower() == "tags":
                tags = [t for t in self.model.tag_model.tag_names if t != "new_tag"]
                print(f"\n  Active tags ({len(tags)}):")
                for i, tag in enumerate(tags):
                    print(f"    {i}: {tag}")
                continue

            if query.lower().startswith("top "):
                try:
                    top_k = int(query.split()[1])
                    print(f"  Set top_k to {top_k}")
                    continue
                except (ValueError, IndexError):
                    pass

            # Retrieve relevant chunks
            print("\n  Searching...")
            chunks = self.retrieve_chunks(query, top_k=top_k)

            if not chunks:
                print("  No relevant documents found.")
                continue

            # Display retrieved chunks
            print(f"\n  {'─' * 60}")
            print(f"  Retrieved {len(chunks)} relevant chunks:")
            print(f"  {'─' * 60}")

            for chunk in chunks:
                print(f"\n  [{chunk['rank']}] Score: {chunk['score']:.4f} | Tag: {chunk['tag']}")
                text_preview = chunk["text"][:200]
                print(f"  {text_preview}{'...' if len(chunk['text']) > 200 else ''}")

            # Generate answer
            print(f"\n  {'─' * 60}")
            print("  Generating answer...")
            print(f"  {'─' * 60}")

            answer = self.generate_answer(query, chunks)
            print(f"\n  DARP > {answer}")


def run_inference(config: DARPConfig):
    """Entry point for inference mode."""
    engine = DARPInference(config)
    engine.chat()
