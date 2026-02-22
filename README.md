# DARP — **D**ifferentiable **A**ugmented **R**etrieval **P**ipeline

A fully **end-to-end differentiable** Retrieval-Augmented Generation pipeline with active learning. Gradients flow from a learned reward model back through the retriever and indexer, enabling the entire system to improve from user feedback.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        STAGE 1: INDEXER                         │
│                                                                 │
│  Document → TokenEmbedder → MultiHeadAttention → WindowModel   │
│                                          ↓            ↓        │
│                                    EmbeddingModel   TagModel    │
│                                          ↓            ↓        │
│                                   chunk_embed(d)   tag_prob(d)  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                       STAGE 2: RETRIEVER                        │
│                                                                 │
│  Query → TokenEmbedder → Attention → RetrieverTagModel          │
│                                  → RetrieverEmbeddingModel      │
│                                          ↓                      │
│                              tag_relevance × cosine_similarity  │
│                                          ↓                      │
│                                  retrieval_scores               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 3: ACTIVE LEARNING                     │
│                                                                 │
│  Select uncertain samples → Query user for relevance scores     │
│  Maintain labeled / unlabeled / queried data pools              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                     STAGE 4: REWARD MODEL                       │
│                                                                 │
│  (query_embed, weighted_chunk_embed) → RewardModel → ŷ ∈ [0,1] │
│  Train on user-provided relevance scores                        │
│  Gradients flow back through all stages                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Loss Formulation

The total training objective is a weighted combination of five loss terms:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{retrieval}} + \lambda_m \mathcal{L}_{\text{metric}} + \mathcal{L}_{\text{reward}} + \lambda_w \mathcal{L}_{\text{window}} + \lambda_t \mathcal{L}_{\text{tag}}$$

where $\lambda_m = 0.5$, $\lambda_w = 0.1$, $\lambda_t = 0.01$ are weighting coefficients.

### 1. Retrieval Loss — $\mathcal{L}_{\text{retrieval}}$

Cross-entropy over retrieval scores. Given a query $q_i$ generated from document $d_i$, the retriever should rank $d_i$ highest:

$$\mathcal{L}_{\text{retrieval}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s(q_i, d_i))}{\sum_{j=1}^{M} \exp(s(q_i, d_j))}$$

where $s(q_i, d_j) = \text{tag\_relevance}(q_i, d_j) \cdot \cos(f_\theta^{(q)}(q_i), \; f_\theta^{(d)}(d_j))$, and:

- $f_\theta^{(q)}$ is the retriever embedding model applied to query $q_i$
- $f_\theta^{(d)}$ is the indexer embedding model applied to document chunk $d_j$
- $\text{tag\_relevance}(q, d) = \sigma_{\text{tag}}(q)^\top \cdot p_{\text{tag}}(d)$ is the dot product of the query's predicted tag distribution and the document's tag assignment

### 2. Metric Learning Loss — $\mathcal{L}_{\text{metric}}$

An **NTXent (InfoNCE) contrastive loss** from `pytorch-metric-learning` that pulls query embeddings closer to their corresponding document chunk embeddings and pushes them away from non-matching chunks:

$$\mathcal{L}_{\text{metric}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\text{sim}(z_{q_i}, z_{d_i}) / \tau)}{\sum_{k \neq i} \exp(\text{sim}(z_{q_i}, z_k) / \tau)}$$

where $z_{q_i} = f_\theta^{(q)}(q_i)$ and $z_{d_i} = f_\theta^{(d)}(d_i)$ are the L2-normalized embeddings, $\text{sim}(\cdot)$ is cosine similarity, and $\tau = 0.1$ is the temperature.

### 3. Reward Loss — $\mathcal{L}_{\text{reward}}$

MSE between the reward model's predicted relevance $\hat{y}_i$ and the user-provided relevance score $y_i$:

$$\mathcal{L}_{\text{reward}} = \frac{1}{|\mathcal{D}_L|}\sum_{i \in \mathcal{D}_L} (\hat{y}_i - y_i)^2$$

where $\mathcal{D}_L$ is the set of all labeled (query, chunk) pairs accumulated across training epochs via active learning. The reward model $R_\phi$ takes as input:

$$\hat{y}_i = R_\phi\left(f_\theta^{(q)}(q_i), \;\sum_j w_{ij} \cdot f_\theta^{(d)}(d_j)\right)$$

where $w_{ij} = \text{softmax}(s(q_i, d_j) / \tau_{\text{topk}})$ are the soft top-$k$ retrieval weights. **This is the key to end-to-end differentiability**: gradients from $\mathcal{L}_{\text{reward}}$ flow through $R_\phi$, through $w_{ij}$ and $f_\theta^{(q)}$, and back into the indexer models $f_\theta^{(d)}$.

### 4. Window Regularization — $\mathcal{L}_{\text{window}}$

Encourages the window model $W_\theta$ to predict valid windows (start before end):

$$\mathcal{L}_{\text{window}} = \frac{1}{B}\sum_{i=1}^{B} \text{ReLU}\left(\mathbb{E}[\text{start}_i] - \mathbb{E}[\text{end}_i] + 1\right)$$

where $\mathbb{E}[\text{start}_i] = \sum_k k \cdot p_{\text{start}}^{(i)}(k)$ is the expected start position (and similarly for end) from the softmax distributions output by $W_\theta$.

### 5. Tag Diversity Loss — $\mathcal{L}_{\text{tag}}$

Maximizes entropy of tag assignments to encourage diverse tag usage:

$$\mathcal{L}_{\text{tag}} = \frac{1}{B}\sum_{i=1}^{B} \sum_{t=1}^{T} p_{\text{tag}}^{(i)}(t) \log p_{\text{tag}}^{(i)}(t)$$

This is the negative entropy of the tag distribution $T_\theta(d_i)$, which when minimized encourages the tag model to spread probability mass across different tags rather than collapsing to a single tag.

---

## Differentiable Operations

All operations in the pipeline are differentiable:

| Operation | Non-differentiable version | Our differentiable version |
|-----------|---------------------------|----------------------------|
| Window slicing | Hard indices `text[i:j]` | Soft attention mask via sigmoid over expected start/end positions |
| Top-$k$ retrieval | `torch.topk` (hard) | Temperature-scaled softmax: $w = \text{softmax}(s / \tau)$ |
| Tag selection | `argmax` | Softmax probability distribution over tags |

---

## File Structure

```
DARP/
├── config.py          # DARPConfig dataclass + argparse CLI
├── models.py          # All neural network models (Stages 1, 2, 4)
├── utils.py           # Corpus loading, tokenization, Ollama wrappers,
│                      #   soft indexing ops, active learning UI
├── trainer.py         # Training loop orchestrating all 4 stages
├── inference.py       # Interactive RAG chat interface
├── main.py            # Entry point (train / inference)
├── medical_text_data  # Sample corpus (medical abstracts)
├── requirements.txt   # Python dependencies
├── DESCRIPTION.md     # Design document
├── README.md          # This file
├── checkpoints/       # Saved model weights + indexed data
│   ├── darp_model.pt              # Final model (used for inference)
│   ├── darp_model_epoch5.pt       # Periodic checkpoint
│   └── darp_model_epochfinal.pt   # Final checkpoint
└── logs/
    ├── training.log   # Detailed training logs (DEBUG level)
    └── inference.log  # Inference session logs
```

### Where Indexed Data Is Stored

After training, the indexed corpus is stored **inside the checkpoint file** (`checkpoints/darp_model.pt`):

- `indexed_embeddings` — tensor of shape `(num_docs, embed_dim)` containing the chunk embeddings for all documents
- `indexed_tags` — tensor of shape `(num_docs, num_tags)` containing the soft tag assignments
- `indexed_texts` — list of the original document text strings

This means the checkpoint is **self-contained** — inference only needs the checkpoint file and the tokenizer (downloaded automatically from HuggingFace).

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Ensure [Ollama](https://ollama.ai) is running locally with a model installed:

```bash
ollama pull gemma3:1b    # or any other model
```

---

## Training

### Basic Training (No Active Learning)

Train without user interaction — the reward model won't receive human feedback:

```bash
source venv/bin/activate
python main.py --mode train \
    --corpus_dir medical_text_data \
    --num_epochs 20 \
    --batch_size 8 \
    --lr 0.001 \
    --ollama_model gemma3:1b \
    --user_queries_per_iter 0
```

### Training with Active Learning (Recommended)

Enable the active learning loop where the system will ask you to rate the relevance of retrieved chunks. This dramatically improves retrieval quality:

```bash
source venv/bin/activate
python main.py --mode train \
    --corpus_dir medical_text_data \
    --num_epochs 20 \
    --batch_size 8 \
    --lr 0.001 \
    --ollama_model gemma3:1b \
    --user_queries_per_iter 5
```

**During training**, the system will periodically present you with a query and a retrieved chunk, and ask you to rate relevance on a scale of 0.0 (irrelevant) to 1.0 (perfect match):

```
======================================================================
  ACTIVE LEARNING - Relevance Evaluation (Chunk #3)
======================================================================

  Query: What is the treatment for hairy cell leukemia?

  Retrieved Chunk:
  Pentostatin induces durable remissions in hairy cell leukemia.
  Fifty patients with hairy cell leukemia were treated with pentostatin...

----------------------------------------------------------------------
  Rate relevance (0.0 = irrelevant, 1.0 = perfect) > 0.9
```

The reward model $R_\phi$ learns to predict your relevance scores, and the gradients from $\mathcal{L}_{\text{reward}}$ flow back through the entire pipeline to improve indexing and retrieval.

**How active learning works:**

1. **Uncertainty sampling**: The system selects the `--user_queries_per_iter` samples where the reward model is most uncertain (predictions closest to 0.5)
2. **You provide labels**: For each selected sample, you see the query and retrieved chunk and rate their relevance
3. **Labeled data accumulates**: All your ratings are stored and used for training across all subsequent epochs
4. **Reward model improves**: As more labeled data accumulates, $\mathcal{L}_{\text{reward}}$ provides stronger gradients to the full pipeline

**Tuning active learning:**

| Flag | Description | Recommendation |
|------|-------------|----------------|
| `--user_queries_per_iter 5` | Number of samples you'll rate per epoch | Start with 3-5 |
| `--uncertainty_threshold 0.5` | Midpoint for uncertainty selection | Usually 0.5 |
| `--reward_lr 0.001` | Reward model learning rate | Same as main LR |

### Training on Your Own Corpus

Place `.txt` files in a directory and point `--corpus_dir` to it:

```bash
python main.py --mode train --corpus_dir /path/to/my/documents --num_epochs 30
```

The corpus loader supports:
- A directory of `.txt` files
- A single text file (paragraphs separated by blank lines)
- The medical_text_data format (tab-separated with category numbers)

### All Training Hyperparameters

```bash
python main.py --help
```

Key flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--lr` | 0.001 | Learning rate for indexer + retriever |
| `--reward_lr` | 0.001 | Learning rate for reward model |
| `--batch_size` | 8 | Documents per batch |
| `--num_epochs` | 20 | Training epochs |
| `--embed_dim` | 128 | Embedding dimension |
| `--num_heads` | 4 | Attention heads in indexer |
| `--chunk_size` | 64 | Maximum window size (tokens) |
| `--num_tags_init` | 10 | Initial tag vocabulary size |
| `--top_k` | 5 | Chunks retrieved per query |
| `--grad_clip` | 1.0 | Gradient clipping norm |
| `--ollama_model` | llama3 | Ollama model for query/tag/answer generation |
| `--checkpoint_path` | checkpoints/darp_model.pt | Where to save the model |

---

## Inference (Chat Interface)

After training, launch the interactive RAG chat:

```bash
source venv/bin/activate
python main.py --mode inference \
    --checkpoint_path checkpoints/darp_model.pt \
    --ollama_model gemma3:1b \
    --top_k 5
```

**Important**: Use the same model architecture flags you used during training (e.g., `--embed_dim`, `--chunk_size`, etc.) so the checkpoint loads correctly.

### Chat Commands

| Command | Action |
|---------|--------|
| `<your question>` | Retrieve relevant chunks and generate an answer |
| `tags` | List all learned document tags |
| `top N` | Set the number of retrieved chunks to N |
| `quit` / `exit` | Exit the chat |

### Example Session

```
  You > What causes premature menopause?

  ────────────────────────────────────────────────────────────
  Retrieved 3 relevant chunks:
  ────────────────────────────────────────────────────────────

  [1] Score: 0.0589 | Tag: genetics
  Premature menopause because of an inherited deletion in the long arm
  of the X-chromosome. A family is described in which both a mother
  and an infertile daughter had premature menopause...

  ────────────────────────────────────────────────────────────
  Generating answer...
  ────────────────────────────────────────────────────────────

  DARP > Premature menopause can be caused by an inherited deletion in
  the long arm of the X-chromosome...
```

---

## Training Logs

All training details are written to `logs/training.log` with DEBUG-level detail including:

- Per-batch window regularization and tag entropy
- Per-document tag assignments with confidence scores
- Start/end probability distributions for each batch
- Chunk embedding shapes and values
- Retrieval scores and top-k rankings
- Reward model predictions vs. user-provided targets
- Gradient norms
- Per-epoch loss breakdowns

Console output shows INFO-level summaries:

```
  Total loss: 4.3216
    ├── Retrieval loss: 4.2652
    ├── Metric (NTXent) loss: 4.6194
    ├── Reward loss: 0.0676
    ├── Window reg: 0.0659
    └── Tag diversity: -1.7909
```

---

## Dependencies

- **PyTorch** — neural network framework
- **pytorch-metric-learning** — NTXentLoss for contrastive embedding learning
- **Transformers** — HuggingFace tokenizer (bert-base-uncased)
- **Ollama** — local LLM for query generation, tag generation, and answer generation
