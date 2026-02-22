"""
trainer.py - Training Loop for DARP
====================================
Implements the end-to-end training pipeline:

  1. STAGE 1 (Indexing): Process corpus documents through the indexer
  2. STAGE 2 (Retrieval): Generate synthetic queries, train retriever
  3. STAGE 3 (Active Learning): Select uncertain samples, query user
  4. STAGE 4 (Reward Model): Train reward model on user feedback,
     backpropagate through entire pipeline

Includes detailed logging of all model outputs and loss values,
written to both console and log file.
"""

import os
import time
import json
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pytorch_metric_learning import losses as metric_losses

from config import DARPConfig
from models import DARPipeline
from utils import (
    setup_logger,
    load_corpus,
    get_tokenizer,
    tokenize_documents,
    tokens_to_text,
    set_seed,
    generate_synthetic_query,
    generate_new_tag,
    get_user_relevance_score,
    select_uncertain_samples,
    cosine_similarity_matrix,
    compute_soft_topk,
)


class DARPTrainer:
    """
    End-to-end trainer for the Differentiable Adaptive RAG Pipeline.

    Orchestrates the four stages:
      Stage 1 - Indexing: documents → chunk embeddings + tags
      Stage 2 - Retrieval: queries → relevant chunks
      Stage 3 - Active Learning: uncertain samples → user feedback
      Stage 4 - Reward Model: user scores → gradient updates to full pipeline
    """

    def __init__(self, config: DARPConfig):
        self.config = config
        self.device = config.device

        # Setup logging
        self.logger = setup_logger(config.log_dir, config.log_file)
        self.logger.info("=" * 70)
        self.logger.info("DARP Trainer Initialized")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Config: {config}")
        self.logger.info("=" * 70)

        # Set seed for reproducibility
        set_seed(config.seed)

        # Load tokenizer
        self.logger.info(f"Loading tokenizer: {config.tokenizer_name}")
        self.tokenizer = get_tokenizer(config.tokenizer_name)
        vocab_size = self.tokenizer.vocab_size

        # Initialize pipeline model
        self.logger.info("Initializing DARPipeline model...")
        self.model = DARPipeline(config).to(self.device)
        self.model.set_vocab_size(vocab_size)

        # Move token embedder to device
        self.model.token_embedder = self.model.token_embedder.to(self.device)

        # Optimizers
        # Main pipeline optimizer (Stages 1 + 2)
        pipeline_params = list(self.model.indexer_attention.parameters()) + \
                          list(self.model.window_model.parameters()) + \
                          list(self.model.embedding_model.parameters()) + \
                          list(self.model.tag_model.parameters()) + \
                          list(self.model.retriever_tag_model.parameters()) + \
                          list(self.model.retriever_embedding_model.parameters()) + \
                          list(self.model.token_embedder.parameters())

        self.pipeline_optimizer = torch.optim.AdamW(
            pipeline_params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # Reward model optimizer (Stage 4) - separate LR
        self.reward_optimizer = torch.optim.AdamW(
            self.model.reward_model.parameters(),
            lr=config.reward_lr,
            weight_decay=config.weight_decay,
        )

        # Active learning data storage (Stage 3)
        self.labeled_data: List[Dict] = []       # Data with user labels
        self.unlabeled_data: List[Dict] = []     # Data awaiting labels
        self.reward_history: List[float] = []    # Track reward model performance

        # Count total parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,}")

    def load_and_prepare_corpus(self, corpus_path: str) -> List[Dict[str, str]]:
        """Load the corpus and prepare document data."""
        self.logger.info(f"Loading corpus from: {corpus_path}")
        documents = load_corpus(corpus_path)
        self.logger.info(f"Loaded {len(documents)} documents")

        if len(documents) == 0:
            raise ValueError(f"No documents found at {corpus_path}")

        # Log sample documents
        for i, doc in enumerate(documents[:3]):
            self.logger.debug(f"  Doc {i}: {doc['text'][:100]}...")

        return documents

    def create_batches(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, batch_size: int
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Split tensors into batches."""
        num_samples = input_ids.shape[0]
        batches = []
        for i in range(0, num_samples, batch_size):
            batch_ids = input_ids[i:i + batch_size]
            batch_mask = attention_mask[i:i + batch_size]
            batches.append((batch_ids, batch_mask))
        return batches

    def index_corpus(
        self, documents: List[Dict[str, str]]
    ) -> Dict[str, torch.Tensor]:
        """
        STAGE 1 - Index all documents in the corpus.

        Processes documents through the indexer to produce:
          - chunk embeddings for each document
          - tag probability distributions
          - window (start/end) probabilities

        Returns:
            dict with all indexing outputs concatenated across batches
        """
        self.logger.info("=" * 50)
        self.logger.info("STAGE 1: INDEXING - Processing corpus documents")
        self.logger.info("=" * 50)

        # Tokenize all documents
        tokenized = tokenize_documents(
            documents, self.tokenizer,
            max_length=self.config.max_doc_length,
            device=self.device,
        )
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        # Process in batches
        batches = self.create_batches(input_ids, attention_mask, self.config.batch_size)

        all_chunk_embeddings = []
        all_tag_probs = []
        all_start_probs = []
        all_end_probs = []

        for batch_idx, (batch_ids, batch_mask) in enumerate(batches):
            self.logger.debug(f"  Indexing batch {batch_idx + 1}/{len(batches)} "
                              f"(size: {batch_ids.shape[0]})")

            with torch.no_grad() if not self.model.training else torch.enable_grad():
                outputs = self.model.index_documents(batch_ids, batch_mask)

            all_chunk_embeddings.append(outputs["chunk_embeddings"])
            all_tag_probs.append(outputs["tag_probs"])
            all_start_probs.append(outputs["start_probs"])
            all_end_probs.append(outputs["end_probs"])

            # Detailed logging
            self.logger.debug(f"    Chunk embeddings shape: {outputs['chunk_embeddings'].shape}")
            self.logger.debug(f"    Tag probs shape: {outputs['tag_probs'].shape}")
            self.logger.debug(f"    Start probs (sample): {outputs['start_probs'][0, :5].tolist()}")
            self.logger.debug(f"    End probs (sample): {outputs['end_probs'][0, :5].tolist()}")

            # Log predicted tags for this batch
            predicted_tags = outputs["tag_probs"].argmax(dim=-1)
            for i, tag_idx in enumerate(predicted_tags):
                tag_name = self.model.tag_model.get_tag_name(tag_idx.item())
                doc_idx = batch_idx * self.config.batch_size + i
                if doc_idx < len(documents):
                    self.logger.debug(
                        f"    Doc {doc_idx}: tag='{tag_name}' "
                        f"(confidence={outputs['tag_probs'][i, tag_idx].item():.3f})"
                    )

        # Concatenate all results
        result = {
            "chunk_embeddings": torch.cat(all_chunk_embeddings, dim=0),
            "tag_probs": torch.cat(all_tag_probs, dim=0),
            "start_probs": torch.cat(all_start_probs, dim=0),
            "end_probs": torch.cat(all_end_probs, dim=0),
        }

        self.logger.info(f"  Indexed {result['chunk_embeddings'].shape[0]} document chunks")
        self.logger.info(f"  Embedding dimension: {result['chunk_embeddings'].shape[1]}")
        self.logger.info(f"  Number of tags: {self.model.tag_model.num_tags}")

        return result

    def generate_training_queries(
        self, documents: List[Dict[str, str]], num_queries: int
    ) -> Tuple[List[str], torch.Tensor]:
        """
        STAGE 2 - Generate synthetic training queries from documents.

        Uses Ollama to create plausible questions for document chunks.
        Falls back to using document text snippets if Ollama is unavailable.

        Returns:
            queries: list of query strings
            doc_indices: tensor of document indices each query was generated from
        """
        self.logger.info(f"  Generating {num_queries} synthetic training queries...")
        queries = []

        indices = torch.randperm(len(documents))[:num_queries]

        for idx in indices:
            doc = documents[idx.item()]
            try:
                query = generate_synthetic_query(
                    doc["text"],
                    model=self.config.ollama_model,
                    host=self.config.ollama_host,
                )
            except Exception as e:
                # Fallback: create a simple query from the document text
                words = doc["text"].split()[:10]
                query = f"What is discussed regarding {' '.join(words[:5])}?"
                self.logger.debug(f"  Ollama fallback for query generation: {e}")

            queries.append(query)
            self.logger.debug(f"  Query {len(queries)}: {query[:80]}...")

        return queries, indices

    def train_epoch(
        self,
        documents: List[Dict[str, str]],
        epoch: int,
    ) -> Dict[str, float]:
        """
        Run one full training epoch through all four stages.

        Returns:
            dict of loss values for logging
        """
        self.model.train()
        epoch_losses = {
            "total_loss": 0.0,
            "retrieval_loss": 0.0,
            "metric_loss": 0.0,
            "reward_loss": 0.0,
            "tag_diversity_loss": 0.0,
            "window_regularization_loss": 0.0,
        }

        self.logger.info(f"\n{'#' * 70}")
        self.logger.info(f"EPOCH {epoch + 1}/{self.config.num_epochs}")
        self.logger.info(f"{'#' * 70}")

        # ────────────────────────────────────────────
        # STAGE 1: Index the corpus
        # ────────────────────────────────────────────
        tokenized = tokenize_documents(
            documents, self.tokenizer,
            max_length=self.config.max_doc_length,
            device=self.device,
        )
        doc_input_ids = tokenized["input_ids"]
        doc_attention_mask = tokenized["attention_mask"]

        batches = self.create_batches(doc_input_ids, doc_attention_mask, self.config.batch_size)

        all_chunk_embeddings = []
        all_tag_probs = []
        total_window_reg = 0.0
        total_tag_div = 0.0

        for batch_idx, (batch_ids, batch_mask) in enumerate(batches):
            index_outputs = self.model.index_documents(batch_ids, batch_mask)
            all_chunk_embeddings.append(index_outputs["chunk_embeddings"])
            all_tag_probs.append(index_outputs["tag_probs"])

            # Window regularization: encourage start < end
            start_probs = index_outputs["start_probs"]
            end_probs = index_outputs["end_probs"]
            positions = torch.arange(
                start_probs.shape[-1], device=self.device, dtype=torch.float
            )
            expected_start = (start_probs * positions).sum(dim=-1)
            expected_end = (end_probs * positions).sum(dim=-1)
            # Penalize when start >= end
            window_reg = F.relu(expected_start - expected_end + 1.0).mean()
            total_window_reg += window_reg

            # Tag diversity loss: encourage different tags for different docs
            tag_probs = index_outputs["tag_probs"]
            tag_entropy = -(tag_probs * (tag_probs + 1e-8).log()).sum(dim=-1).mean()
            tag_div_loss = -tag_entropy  # Maximize entropy = encourage diversity
            total_tag_div += tag_div_loss

            self.logger.debug(
                f"  Batch {batch_idx + 1}: window_reg={window_reg.item():.4f}, "
                f"tag_entropy={tag_entropy.item():.4f}"
            )

        chunk_embeddings = torch.cat(all_chunk_embeddings, dim=0)
        tag_probs = torch.cat(all_tag_probs, dim=0)

        avg_window_reg = total_window_reg / len(batches)
        avg_tag_div = total_tag_div / len(batches)

        self.logger.info(f"  Stage 1 complete: {chunk_embeddings.shape[0]} chunks indexed")

        # ────────────────────────────────────────────
        # STAGE 2: Generate queries and train retrieval
        # ────────────────────────────────────────────
        self.logger.info("=" * 50)
        self.logger.info("STAGE 2: RETRIEVAL - Training retriever with synthetic queries")
        self.logger.info("=" * 50)

        num_queries = min(self.config.batch_size * 2, len(documents))
        queries, query_doc_indices = self.generate_training_queries(documents, num_queries)

        # Tokenize queries
        query_encoding = self.tokenizer(
            queries,
            padding="max_length",
            truncation=True,
            max_length=self.config.max_doc_length,
            return_tensors="pt",
        )
        query_ids = query_encoding["input_ids"].to(self.device)
        query_mask = query_encoding["attention_mask"].to(self.device)

        # Retrieval forward pass
        retrieval_outputs = self.model.retrieve(
            query_ids, query_mask, chunk_embeddings, tag_probs,
        )

        retrieval_scores = retrieval_outputs["retrieval_scores"]
        query_embedding = retrieval_outputs["query_embedding"]

        # Create pseudo-labels: each query was generated from a specific document,
        # so that document should be the most relevant (correct target for retrieval)
        target_indices = query_doc_indices.to(self.device).clamp(
            max=retrieval_scores.shape[1] - 1
        )

        # Retrieval loss: cross-entropy over retrieval scores
        retrieval_loss = F.cross_entropy(retrieval_scores, target_indices)

        # Metric learning loss (pytorch-metric-learning): contrastive loss
        # to improve the embedding space. Each query embedding should be close
        # to its corresponding chunk embedding and far from others.
        # Concatenate query and chunk embeddings, create labels for pairs.
        target_chunk_embeds = chunk_embeddings[target_indices]  # (num_queries, embed_dim)
        combined_embeds = torch.cat([query_embedding, target_chunk_embeds], dim=0)
        # Labels: query i and chunk i share label i (they form a positive pair)
        ml_labels = torch.cat([
            torch.arange(num_queries, device=self.device),
            torch.arange(num_queries, device=self.device),
        ])
        # Use NTXentLoss (InfoNCE) to pull positive pairs together
        ntxent_loss_fn = metric_losses.NTXentLoss(temperature=0.1)
        ml_loss = ntxent_loss_fn(combined_embeds, ml_labels)

        self.logger.info(f"  Retrieval loss: {retrieval_loss.item():.4f}")
        self.logger.info(f"  Metric learning (NTXent) loss: {ml_loss.item():.4f}")
        self.logger.debug(f"  Retrieval scores shape: {retrieval_scores.shape}")
        self.logger.debug(f"  Top retrieval scores (query 0): "
                          f"{retrieval_scores[0].topk(3).values.tolist()}")

        # ────────────────────────────────────────────
        # STAGE 4: Reward model forward pass
        # ────────────────────────────────────────────
        self.logger.info("=" * 50)
        self.logger.info("STAGE 4: REWARD MODEL - Predicting relevance scores")
        self.logger.info("=" * 50)

        # Soft top-k retrieval weights
        retrieval_weights = compute_soft_topk(
            retrieval_scores, k=self.config.top_k, temperature=0.1
        )

        # Predict relevance with reward model
        predicted_scores = self.model.compute_reward(
            query_embedding, chunk_embeddings, retrieval_weights,
        )

        self.logger.debug(f"  Predicted relevance scores: "
                          f"{predicted_scores.squeeze(-1).tolist()[:5]}")

        # ────────────────────────────────────────────
        # STAGE 3: Active Learning - collect user feedback
        # ────────────────────────────────────────────
        self.logger.info("=" * 50)
        self.logger.info("STAGE 3: ACTIVE LEARNING - Selecting uncertain samples")
        self.logger.info("=" * 50)

        reward_loss = torch.tensor(0.0, device=self.device)

        # Determine which samples need labeling
        labeled_mask = torch.zeros(num_queries, dtype=torch.bool, device=self.device)

        # Check existing labeled data
        for ld in self.labeled_data:
            if ld.get("epoch", -1) == epoch:
                idx = ld.get("query_idx", -1)
                if 0 <= idx < num_queries:
                    labeled_mask[idx] = True

        # Select uncertain samples for user labeling
        # Use squeeze(-1) to safely remove last dim without collapsing batch dim
        uncertain_indices = select_uncertain_samples(
            predicted_scores.squeeze(-1).detach(),
            labeled_mask,
            num_to_select=self.config.user_queries_per_iter,
            threshold=self.config.uncertainty_threshold,
        )

        self.logger.info(f"  Selected {len(uncertain_indices)} samples for user evaluation")
        self.logger.info(f"  Previously labeled: {labeled_mask.sum().item()}")
        self.logger.info(f"  Unlabeled: {(~labeled_mask).sum().item()}")

        # Collect user feedback for uncertain samples
        user_scores = []
        for sel_idx in uncertain_indices:
            sel_idx = sel_idx.item()

            # Get the query text
            query_text = queries[sel_idx] if sel_idx < len(queries) else "unknown query"

            # Get the top retrieved chunk for this query
            top_chunk_idx = retrieval_scores[sel_idx].argmax().item()
            chunk_text = documents[top_chunk_idx]["text"] if top_chunk_idx < len(documents) else "unknown chunk"

            # Ask user for relevance score
            user_score = get_user_relevance_score(query_text, chunk_text, sel_idx)
            user_scores.append(user_score)

            # Store labeled data
            self.labeled_data.append({
                "epoch": epoch,
                "query_idx": sel_idx,
                "query_text": query_text,
                "chunk_idx": top_chunk_idx,
                "user_score": user_score,
                "predicted_score": predicted_scores[sel_idx].item(),
            })

            self.logger.info(
                f"    Sample {sel_idx}: user_score={user_score:.2f}, "
                f"predicted={predicted_scores[sel_idx].item():.4f}"
            )

        # Train reward model on ALL labeled data
        if self.labeled_data:
            self.logger.info(f"  Training reward model on {len(self.labeled_data)} labeled samples")

            # Collect labeled scores and predictions
            labeled_predictions = []
            labeled_targets = []

            for ld in self.labeled_data:
                qidx = ld["query_idx"]
                if qidx < predicted_scores.shape[0]:
                    labeled_predictions.append(predicted_scores[qidx])
                    labeled_targets.append(ld["user_score"])

            if labeled_predictions:
                # squeeze(-1) to safely remove trailing dim, keep batch dim
                pred_tensor = torch.stack(labeled_predictions).squeeze(-1)
                target_tensor = torch.tensor(
                    labeled_targets, device=self.device, dtype=torch.float
                )

                # Ensure matching shapes for MSE loss
                if pred_tensor.dim() == 0:
                    pred_tensor = pred_tensor.unsqueeze(0)
                if target_tensor.dim() == 0:
                    target_tensor = target_tensor.unsqueeze(0)

                # MSE loss between predicted and user-provided scores
                reward_loss = F.mse_loss(pred_tensor, target_tensor)

                self.logger.info(f"  Reward model MSE loss: {reward_loss.item():.4f}")
                pred_list = pred_tensor.tolist() if pred_tensor.dim() > 0 else [pred_tensor.item()]
                tgt_list = target_tensor.tolist() if target_tensor.dim() > 0 else [target_tensor.item()]
                self.logger.debug(
                    f"  Predictions vs targets: "
                    f"{list(zip(pred_list[:3], tgt_list[:3]))}"
                )

        # Track reward model performance
        self.reward_history.append(reward_loss.item())

        # ────────────────────────────────────────────
        # COMBINED LOSS AND BACKPROPAGATION
        # ────────────────────────────────────────────
        self.logger.info("=" * 50)
        self.logger.info("BACKPROPAGATION - End-to-end gradient update")
        self.logger.info("=" * 50)

        # Combined loss (end-to-end differentiable)
        total_loss = (
            retrieval_loss
            + 0.5 * ml_loss  # metric learning contrastive loss
            + reward_loss
            + 0.1 * avg_window_reg
            + 0.01 * avg_tag_div
        )

        # Zero gradients
        self.pipeline_optimizer.zero_grad()
        self.reward_optimizer.zero_grad()

        # Backward pass - gradients flow from reward model through retriever to indexer
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip
        )

        # Step optimizers
        self.pipeline_optimizer.step()
        self.reward_optimizer.step()

        # Log losses
        epoch_losses["total_loss"] = total_loss.item()
        epoch_losses["retrieval_loss"] = retrieval_loss.item()
        epoch_losses["metric_loss"] = ml_loss.item()
        epoch_losses["reward_loss"] = reward_loss.item()
        epoch_losses["tag_diversity_loss"] = avg_tag_div.item()
        epoch_losses["window_regularization_loss"] = avg_window_reg.item()

        self.logger.info(f"  Total loss: {total_loss.item():.4f}")
        self.logger.info(f"    ├── Retrieval loss: {retrieval_loss.item():.4f}")
        self.logger.info(f"    ├── Metric (NTXent) loss: {ml_loss.item():.4f}")
        self.logger.info(f"    ├── Reward loss: {reward_loss.item():.4f}")
        self.logger.info(f"    ├── Window reg: {avg_window_reg.item():.4f}")
        self.logger.info(f"    └── Tag diversity: {avg_tag_div.item():.4f}")

        # Log gradient norms
        total_grad_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.data.norm(2).item() ** 2
        total_grad_norm = total_grad_norm ** 0.5
        self.logger.debug(f"  Total gradient norm: {total_grad_norm:.4f}")

        return epoch_losses

    def train(self, corpus_path: str):
        """
        Main training loop. Runs all epochs.

        Args:
            corpus_path: path to corpus file or directory
        """
        self.logger.info("=" * 70)
        self.logger.info("STARTING DARP TRAINING")
        self.logger.info("=" * 70)

        # Load corpus
        documents = self.load_and_prepare_corpus(corpus_path)

        # Training loop
        all_losses = []
        start_time = time.time()

        for epoch in range(self.config.num_epochs):
            epoch_start = time.time()

            epoch_losses = self.train_epoch(documents, epoch)
            all_losses.append(epoch_losses)

            epoch_time = time.time() - epoch_start
            self.logger.info(f"\nEpoch {epoch + 1} completed in {epoch_time:.1f}s")
            self.logger.info(f"Reward model history: {self.reward_history[-5:]}")

            # Save checkpoint periodically
            if (epoch + 1) % 5 == 0 or (epoch + 1) == self.config.num_epochs:
                self.save_checkpoint(epoch + 1)

        total_time = time.time() - start_time
        self.logger.info(f"\n{'=' * 70}")
        self.logger.info(f"TRAINING COMPLETE in {total_time:.1f}s")
        self.logger.info(f"{'=' * 70}")

        # Final summary
        self.logger.info("Loss progression:")
        for i, losses in enumerate(all_losses):
            self.logger.info(
                f"  Epoch {i + 1}: total={losses['total_loss']:.4f} "
                f"retrieval={losses['retrieval_loss']:.4f} "
                f"metric={losses['metric_loss']:.4f} "
                f"reward={losses['reward_loss']:.4f}"
            )

        # Save final index for inference
        self.logger.info("Building final index for inference...")
        self.model.eval()
        with torch.no_grad():
            final_index = self.index_corpus(documents)
            self.model.indexed_embeddings = final_index["chunk_embeddings"]
            self.model.indexed_tags = final_index["tag_probs"]
            self.model.indexed_texts = [doc["text"] for doc in documents]

        self.save_checkpoint("final")
        self.logger.info("Training complete. Model saved.")

    def save_checkpoint(self, label):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(self.config.checkpoint_path) or "checkpoints", exist_ok=True)

        # Build checkpoint path with label
        base, ext = os.path.splitext(self.config.checkpoint_path)
        path = f"{base}_epoch{label}{ext}"

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "pipeline_optimizer": self.pipeline_optimizer.state_dict(),
            "reward_optimizer": self.reward_optimizer.state_dict(),
            "config": self.config.__dict__,
            "tag_names": self.model.tag_model.tag_names,
            "labeled_data": self.labeled_data,
            "reward_history": self.reward_history,
        }

        # Save indexed data if available
        if self.model.indexed_embeddings is not None:
            checkpoint["indexed_embeddings"] = self.model.indexed_embeddings
            checkpoint["indexed_tags"] = self.model.indexed_tags
            checkpoint["indexed_texts"] = self.model.indexed_texts

        torch.save(checkpoint, path)
        self.logger.info(f"  Checkpoint saved: {path}")

        # Also save as the default checkpoint path for inference
        if str(label) == "final":
            torch.save(checkpoint, self.config.checkpoint_path)
            self.logger.info(f"  Final model saved: {self.config.checkpoint_path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        self.logger.info(f"Loading checkpoint from: {path}")
        checkpoint = torch.load(path, map_location=self.device)

        # Restore tag names before loading state dict (needed for tag embedding size)
        if "tag_names" in checkpoint:
            tag_names = checkpoint["tag_names"]
            # Resize tag embeddings if needed
            current_num = self.model.tag_model.num_tags
            needed_num = len(tag_names)
            if needed_num > current_num:
                for _ in range(needed_num - current_num):
                    self.model.tag_model.add_tag("placeholder", device=self.device)
            self.model.tag_model.tag_names = tag_names

        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        if "pipeline_optimizer" in checkpoint:
            try:
                self.pipeline_optimizer.load_state_dict(checkpoint["pipeline_optimizer"])
            except Exception:
                self.logger.warning("Could not load pipeline optimizer state")

        if "reward_optimizer" in checkpoint:
            try:
                self.reward_optimizer.load_state_dict(checkpoint["reward_optimizer"])
            except Exception:
                self.logger.warning("Could not load reward optimizer state")

        if "labeled_data" in checkpoint:
            self.labeled_data = checkpoint["labeled_data"]

        if "reward_history" in checkpoint:
            self.reward_history = checkpoint["reward_history"]

        # Restore indexed data
        if "indexed_embeddings" in checkpoint:
            self.model.indexed_embeddings = checkpoint["indexed_embeddings"]
            self.model.indexed_tags = checkpoint["indexed_tags"]
            self.model.indexed_texts = checkpoint["indexed_texts"]

        self.logger.info("Checkpoint loaded successfully")
