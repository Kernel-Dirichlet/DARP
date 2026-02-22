"""
models.py - Neural Network Models for DARP
===========================================
Contains all differentiable models for the pipeline:

  STAGE 1 - INDEXER:
    - IndexerAttention: Multi-headed attention block for document encoding
    - WindowModel: Shallow MLP that predicts start/end probability distributions
    - EmbeddingModel: Computes dense chunk embeddings from windowed tokens
    - TagModel: Predicts tag distribution over existing tags + "new_tag"

  STAGE 2 - RETRIEVER:
    - RetrieverTagModel: Maps query to a tag distribution
    - RetrieverEmbeddingModel: Maps query to an embedding for similarity search

  STAGE 4 - REWARD MODEL:
    - RewardModel: Predicts user relevance scores from (query, chunk) pairs

  FULL PIPELINE:
    - DARPipeline: End-to-end differentiable pipeline combining all stages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

from utils import soft_window_extract, cosine_similarity_matrix, compute_soft_topk


# ═══════════════════════════════════════════════════════════════════
# STAGE 1: INDEXER MODELS
# ═══════════════════════════════════════════════════════════════════


class IndexerAttention(nn.Module):
    """
    STAGE 1 - Multi-Headed Attention block for document encoding.

    Takes token embeddings from a document and applies self-attention
    to produce context-aware representations. This is the foundation
    of the indexer - it processes raw document tokens into rich
    representations that the window, embedding, and tag models use.
    """

    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int):
        super().__init__()
        # Token embedding projection (from vocab-level to model dim)
        self.input_proj = nn.Linear(embed_dim, embed_dim)

        # Multi-headed self-attention
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # Feed-forward after attention
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(
        self, token_embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            token_embeddings: (batch, seq_len, embed_dim)
            attention_mask: (batch, seq_len) - 1 for valid tokens, 0 for padding

        Returns:
            encoded: (batch, seq_len, embed_dim) - context-aware token representations
        """
        x = self.input_proj(token_embeddings)

        # Convert attention_mask to key_padding_mask format (True = ignore)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)

        # Self-attention with residual
        attn_out, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + attn_out)

        # FFN with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class WindowModel(nn.Module):
    """
    STAGE 1 - Window prediction model (shallow MLP).

    Predicts which section of the document to chunk by outputting
    probability distributions over start and end indices.

    Example: For "The cat is on the roof", might output high probability
    at start=0, end=3 to represent the chunk "The cat is".

    The output dimension equals the document chunk size. We apply softmax
    to get probability distributions over possible start and end indices.
    """

    def __init__(self, embed_dim: int, chunk_size: int, hidden_dim: int):
        super().__init__()
        self.chunk_size = chunk_size

        # Pooling to get document-level representation
        self.pool = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
        )

        # Start index predictor
        self.start_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, chunk_size),
        )

        # End index predictor
        self.end_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, chunk_size),
        )

    def forward(self, encoded_tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            encoded_tokens: (batch, seq_len, embed_dim) from IndexerAttention
            attention_mask: (batch, seq_len)

        Returns:
            start_probs: (batch, chunk_size) - softmax over start positions
            end_probs: (batch, chunk_size) - softmax over end positions
        """
        # Mean pool over valid tokens
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (encoded_tokens * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            pooled = encoded_tokens.mean(dim=1)

        h = self.pool(pooled)  # (batch, hidden_dim)

        start_logits = self.start_head(h)  # (batch, chunk_size)
        end_logits = self.end_head(h)  # (batch, chunk_size)

        # Apply softmax to get probability distributions
        start_probs = F.softmax(start_logits, dim=-1)
        end_probs = F.softmax(end_logits, dim=-1)

        return start_probs, end_probs


class EmbeddingModel(nn.Module):
    """
    STAGE 1 - Chunk embedding model.

    Takes the windowed (soft-extracted) chunk representation and
    produces a dense embedding vector for storage and retrieval.
    The embedding is computed from the output of the window model,
    representing the document chunk defined by the predicted window.
    """

    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, windowed_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            windowed_embedding: (batch, embed_dim) - from soft_window_extract

        Returns:
            chunk_embedding: (batch, embed_dim) - normalized dense embedding
        """
        x = self.net(windowed_embedding)
        x = self.norm(x)
        return F.normalize(x, p=2, dim=-1)


class TagModel(nn.Module):
    """
    STAGE 1 - Tag prediction model.

    Inputs the document chunk context (from attention + window) and
    proposes a tag (categorical variable) for the chunk.

    Outputs a probability distribution over existing tags + "new_tag".
    If "new_tag" has the highest probability, an Ollama model generates
    a new tag name. Duplicate tags are avoided by maintaining a running
    list of tags.

    The tag embedding table grows dynamically as new tags are created.
    """

    def __init__(self, embed_dim: int, tag_embed_dim: int, num_tags_init: int, hidden_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.tag_embed_dim = tag_embed_dim
        self.num_tags = num_tags_init + 1  # +1 for "new_tag" slot

        # Tag embedding table: learnable embeddings for each tag
        # Last slot is always "new_tag"
        self.tag_embeddings = nn.Parameter(
            torch.randn(self.num_tags, tag_embed_dim) * 0.1
        )

        # Project chunk representation to tag space
        self.chunk_to_tag = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, tag_embed_dim),
        )

        # Running list of tag names (not a parameter, just bookkeeping)
        self.tag_names: List[str] = ["unassigned"] * num_tags_init + ["new_tag"]

    def forward(self, chunk_repr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            chunk_repr: (batch, embed_dim) - windowed chunk representation

        Returns:
            tag_probs: (batch, num_tags) - probability over tags including "new_tag"
        """
        # Project chunk to tag space
        tag_query = self.chunk_to_tag(chunk_repr)  # (batch, tag_embed_dim)

        # Compute similarity to each tag embedding
        tag_logits = torch.matmul(tag_query, self.tag_embeddings.t())  # (batch, num_tags)

        tag_probs = F.softmax(tag_logits, dim=-1)
        return tag_probs

    def add_tag(self, tag_name: str, device: str = "cpu"):
        """
        Expand the tag vocabulary when "new_tag" is selected.
        The new tag takes the position of the last "new_tag" slot,
        and a fresh "new_tag" slot is appended.
        """
        # Replace the "new_tag" slot with the actual tag name
        new_tag_idx = len(self.tag_names) - 1
        self.tag_names[new_tag_idx] = tag_name

        # Add a new "new_tag" slot
        self.tag_names.append("new_tag")

        # Expand tag embeddings
        new_embedding = torch.randn(1, self.tag_embed_dim, device=device) * 0.1
        self.tag_embeddings = nn.Parameter(
            torch.cat([self.tag_embeddings.data, new_embedding], dim=0)
        )
        self.num_tags += 1

    def get_tag_name(self, tag_idx: int) -> str:
        """Get the tag name for a given index."""
        if tag_idx < len(self.tag_names):
            return self.tag_names[tag_idx]
        return "unknown"


# ═══════════════════════════════════════════════════════════════════
# STAGE 2: RETRIEVER MODELS
# ═══════════════════════════════════════════════════════════════════


class RetrieverTagModel(nn.Module):
    """
    STAGE 2 - Maps a query to a tag distribution.

    Given a query, predicts which tags are most relevant. This narrows
    the search space before embedding-based retrieval.

    Example: Query "what is the capital of France" → high probability
    on tags "geography" and "capital cities".
    """

    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.query_encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self, query_embedding: torch.Tensor, tag_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            query_embedding: (batch, embed_dim) - encoded query
            tag_embeddings: (num_tags, tag_embed_dim) - from TagModel

        Returns:
            tag_scores: (batch, num_tags) - relevance score per tag
        """
        # Project query to tag-compatible space
        # We'll use a projection that maps to tag_embed_dim
        q = self.query_encoder(query_embedding)  # (batch, embed_dim)

        # Simple dot-product attention over tags
        # First project q to tag_embed_dim
        tag_dim = tag_embeddings.shape[-1]
        if q.shape[-1] != tag_dim:
            # Use a linear projection stored as buffer or just truncate/pad
            q = q[..., :tag_dim]

        scores = torch.matmul(q, tag_embeddings.t())  # (batch, num_tags)
        return scores


class RetrieverEmbeddingModel(nn.Module):
    """
    STAGE 2 - Maps a query to an embedding vector for similarity search.

    After the tag model narrows down candidate chunks by tag,
    this model produces a query embedding that is compared against
    chunk embeddings (from Stage 1) using cosine similarity.

    Only chunks under the predicted tag(s) are searched.
    """

    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_embedding: (batch, embed_dim) - raw query representation

        Returns:
            query_embed: (batch, embed_dim) - normalized query embedding
        """
        x = self.net(query_embedding)
        x = self.norm(x)
        return F.normalize(x, p=2, dim=-1)


# ═══════════════════════════════════════════════════════════════════
# STAGE 4: REWARD MODEL
# ═══════════════════════════════════════════════════════════════════


class RewardModel(nn.Module):
    """
    STAGE 4 - Reward model that predicts user relevance scores.

    Takes as input the query embedding and retrieved chunk embeddings,
    and outputs a predicted relevance score. This model is trained
    via supervision to predict the user's relevance evaluation.

    The reward model enables end-to-end differentiability: gradients
    from its predictions flow back through the retriever and indexer
    to update their parameters based on user feedback.

    Active Learning Integration (Stage 3):
      - The model predicts scores for all query-chunk pairs
      - Uncertain predictions (close to 0.5) are selected for user labeling
      - Labeled data trains the reward model, which in turn trains the pipeline
    """

    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()

        # Combine query and chunk embeddings
        self.combiner = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # Output in [0, 1] range like relevance score
        )

    def forward(
        self, query_embedding: torch.Tensor, chunk_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            query_embedding: (batch, embed_dim) - query representation
            chunk_embedding: (batch, embed_dim) - chunk representation

        Returns:
            score: (batch, 1) - predicted relevance score in [0, 1]
        """
        combined = torch.cat([query_embedding, chunk_embedding], dim=-1)
        return self.combiner(combined)


# ═══════════════════════════════════════════════════════════════════
# TOKEN EMBEDDING LAYER
# ═══════════════════════════════════════════════════════════════════


class TokenEmbedder(nn.Module):
    """
    Converts token IDs to dense embeddings.
    Uses a learnable embedding table + positional embeddings.
    """

    def __init__(self, vocab_size: int, embed_dim: int, max_length: int = 512):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embed = nn.Embedding(max_length, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) - token IDs

        Returns:
            embeddings: (batch, seq_len, embed_dim)
        """
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        tok_emb = self.token_embed(input_ids)
        pos_emb = self.pos_embed(positions)

        return self.norm(tok_emb + pos_emb)


# ═══════════════════════════════════════════════════════════════════
# FULL PIPELINE: END-TO-END DIFFERENTIABLE
# ═══════════════════════════════════════════════════════════════════


class DARPipeline(nn.Module):
    """
    DARP - Differentiable Adaptive RAG Pipeline (Full Model).

    Combines all stages into a single end-to-end differentiable model:

    1. INDEXING: document → attention → window → chunk embedding + tag
    2. RETRIEVAL: query → tag prediction → filtered embedding search → top-k chunks
    3. REWARD: (query, retrieved_chunks) → predicted relevance scores

    The pipeline is designed so that gradients from the reward model
    flow all the way back through retrieval and indexing, enabling
    joint optimization based on user feedback (Stage 3 - Active Learning).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Token embedder (shared between indexer and retriever)
        # We'll get vocab_size from the tokenizer later; use a default for init
        self.token_embedder = None  # Initialized in set_vocab_size()

        # ── STAGE 1: Indexer ──
        self.indexer_attention = IndexerAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            hidden_dim=config.indexer_hidden_dim,
        )
        self.window_model = WindowModel(
            embed_dim=config.embed_dim,
            chunk_size=config.chunk_size,
            hidden_dim=config.indexer_hidden_dim,
        )
        self.embedding_model = EmbeddingModel(
            embed_dim=config.embed_dim,
            hidden_dim=config.indexer_hidden_dim,
        )
        self.tag_model = TagModel(
            embed_dim=config.embed_dim,
            tag_embed_dim=config.tag_embed_dim,
            num_tags_init=config.num_tags_init,
            hidden_dim=config.indexer_hidden_dim,
        )

        # ── STAGE 2: Retriever ──
        self.retriever_tag_model = RetrieverTagModel(
            embed_dim=config.embed_dim,
            hidden_dim=config.retriever_hidden_dim,
        )
        self.retriever_embedding_model = RetrieverEmbeddingModel(
            embed_dim=config.embed_dim,
            hidden_dim=config.retriever_hidden_dim,
        )

        # ── STAGE 4: Reward Model ──
        self.reward_model = RewardModel(
            embed_dim=config.embed_dim,
            hidden_dim=config.reward_hidden_dim,
        )

        # ── Index storage (populated during indexing) ──
        self.indexed_embeddings: Optional[torch.Tensor] = None  # (num_chunks, embed_dim)
        self.indexed_tags: Optional[torch.Tensor] = None  # (num_chunks, num_tags) soft assignments
        self.indexed_texts: List[str] = []
        self.indexed_windows: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def set_vocab_size(self, vocab_size: int):
        """Initialize the token embedder with the correct vocab size."""
        self.token_embedder = TokenEmbedder(
            vocab_size=vocab_size,
            embed_dim=self.config.embed_dim,
            max_length=self.config.max_doc_length,
        ).to(next(self.parameters()).device if list(self.parameters()) else "cpu")

    def index_documents(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        STAGE 1 - Index a batch of documents.

        Pipeline: tokens → embedder → attention → window → chunk_embed + tag

        Args:
            input_ids: (batch, seq_len) - tokenized document IDs
            attention_mask: (batch, seq_len) - attention mask

        Returns:
            dict with:
                'chunk_embeddings': (batch, embed_dim)
                'tag_probs': (batch, num_tags)
                'start_probs': (batch, chunk_size)
                'end_probs': (batch, chunk_size)
                'encoded_tokens': (batch, seq_len, embed_dim)
        """
        # Step 1: Token embeddings
        token_embeds = self.token_embedder(input_ids)  # (batch, seq_len, embed_dim)

        # Step 2: Multi-headed attention encoding
        encoded = self.indexer_attention(token_embeds, attention_mask)  # (batch, seq_len, embed_dim)

        # Step 3: Window prediction (start/end probabilities)
        # Truncate/pad encoded to chunk_size for window model
        chunk_size = self.config.chunk_size
        if encoded.shape[1] > chunk_size:
            encoded_for_window = encoded[:, :chunk_size, :]
            mask_for_window = attention_mask[:, :chunk_size] if attention_mask is not None else None
        else:
            pad_len = chunk_size - encoded.shape[1]
            encoded_for_window = F.pad(encoded, (0, 0, 0, pad_len))
            mask_for_window = F.pad(attention_mask, (0, pad_len)) if attention_mask is not None else None

        start_probs, end_probs = self.window_model(encoded_for_window, mask_for_window)

        # Step 4: Soft window extraction → chunk representation
        windowed = soft_window_extract(encoded_for_window, start_probs, end_probs)  # (batch, embed_dim)

        # Step 5: Chunk embedding
        chunk_embeddings = self.embedding_model(windowed)  # (batch, embed_dim)

        # Step 6: Tag prediction
        tag_probs = self.tag_model(windowed)  # (batch, num_tags)

        return {
            "chunk_embeddings": chunk_embeddings,
            "tag_probs": tag_probs,
            "start_probs": start_probs,
            "end_probs": end_probs,
            "encoded_tokens": encoded,
            "windowed_repr": windowed,
        }

    def retrieve(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor,
        chunk_embeddings: torch.Tensor,
        tag_probs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        STAGE 2 - Retrieve relevant chunks for a query.

        Pipeline: query tokens → embedder → attention → query_embed
                  query_embed → tag_model → filter by tag
                  query_embed → embedding_model → similarity search → top-k

        Args:
            query_ids: (batch_q, seq_len) - tokenized query IDs
            query_mask: (batch_q, seq_len) - query attention mask
            chunk_embeddings: (num_chunks, embed_dim) - indexed chunk embeddings
            tag_probs: (num_chunks, num_tags) - tag distributions of indexed chunks

        Returns:
            dict with:
                'retrieval_scores': (batch_q, num_chunks) - relevance scores
                'query_embedding': (batch_q, embed_dim)
                'tag_scores': (batch_q, num_tags) - query tag distribution
        """
        # Encode query
        query_token_embeds = self.token_embedder(query_ids)
        query_encoded = self.indexer_attention(query_token_embeds, query_mask)

        # Pool query
        if query_mask is not None:
            mask = query_mask.unsqueeze(-1).float()
            query_pooled = (query_encoded * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        else:
            query_pooled = query_encoded.mean(dim=1)

        # Stage 2a: Query → Tag distribution
        tag_scores = self.retriever_tag_model(
            query_pooled, self.tag_model.tag_embeddings
        )  # (batch_q, num_tags)
        tag_weights = F.softmax(tag_scores, dim=-1)  # (batch_q, num_tags)

        # Compute tag-based relevance: how well each chunk's tags align with query tags
        # tag_probs: (num_chunks, num_tags), tag_weights: (batch_q, num_tags)
        tag_relevance = torch.matmul(tag_weights, tag_probs.t())  # (batch_q, num_chunks)

        # Stage 2b: Query → Embedding for similarity search
        query_embedding = self.retriever_embedding_model(query_pooled)  # (batch_q, embed_dim)

        # Cosine similarity between query and chunk embeddings
        embed_similarity = cosine_similarity_matrix(query_embedding, chunk_embeddings)  # (batch_q, num_chunks)

        # Combine tag relevance and embedding similarity
        retrieval_scores = tag_relevance * embed_similarity  # (batch_q, num_chunks)

        return {
            "retrieval_scores": retrieval_scores,
            "query_embedding": query_embedding,
            "tag_scores": tag_scores,
        }

    def compute_reward(
        self,
        query_embedding: torch.Tensor,
        chunk_embeddings: torch.Tensor,
        retrieval_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        STAGE 4 - Compute predicted relevance scores using the reward model.

        Uses soft attention over retrieved chunks to maintain differentiability.

        Args:
            query_embedding: (batch_q, embed_dim)
            chunk_embeddings: (num_chunks, embed_dim)
            retrieval_weights: (batch_q, num_chunks) - soft retrieval weights

        Returns:
            predicted_scores: (batch_q, 1) - predicted relevance
        """
        # Weighted sum of chunk embeddings based on retrieval weights
        # retrieval_weights: (batch_q, num_chunks), chunk_embeddings: (num_chunks, embed_dim)
        weighted_chunks = torch.matmul(retrieval_weights, chunk_embeddings)  # (batch_q, embed_dim)

        # Reward model prediction
        predicted_scores = self.reward_model(query_embedding, weighted_chunks)  # (batch_q, 1)

        return predicted_scores

    def forward(
        self,
        doc_input_ids: torch.Tensor,
        doc_attention_mask: torch.Tensor,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through the entire DARP pipeline.

        This is the end-to-end differentiable path:
        documents → index → query → retrieve → reward prediction

        Args:
            doc_input_ids: (num_docs, seq_len)
            doc_attention_mask: (num_docs, seq_len)
            query_input_ids: (num_queries, seq_len)
            query_attention_mask: (num_queries, seq_len)

        Returns:
            dict with all intermediate and final outputs
        """
        # ── STAGE 1: Index documents ──
        index_outputs = self.index_documents(doc_input_ids, doc_attention_mask)

        # ── STAGE 2: Retrieve for queries ──
        retrieval_outputs = self.retrieve(
            query_input_ids,
            query_attention_mask,
            index_outputs["chunk_embeddings"],
            index_outputs["tag_probs"],
        )

        # Soft top-k selection for differentiability
        retrieval_weights = compute_soft_topk(
            retrieval_outputs["retrieval_scores"],
            k=self.config.top_k,
            temperature=0.1,
        )

        # ── STAGE 4: Reward prediction ──
        predicted_scores = self.compute_reward(
            retrieval_outputs["query_embedding"],
            index_outputs["chunk_embeddings"],
            retrieval_weights,
        )

        return {
            # Stage 1 outputs
            "chunk_embeddings": index_outputs["chunk_embeddings"],
            "tag_probs": index_outputs["tag_probs"],
            "start_probs": index_outputs["start_probs"],
            "end_probs": index_outputs["end_probs"],
            "windowed_repr": index_outputs["windowed_repr"],
            # Stage 2 outputs
            "retrieval_scores": retrieval_outputs["retrieval_scores"],
            "retrieval_weights": retrieval_weights,
            "query_embedding": retrieval_outputs["query_embedding"],
            "tag_scores": retrieval_outputs["tag_scores"],
            # Stage 4 outputs
            "predicted_relevance": predicted_scores,
        }
