# Architecture Documentation

## Overview

This project implements a small Language Model (LLM) named **MicroGPT**. It is a Decoder-only Transformer model, similar in architecture to GPT-2/3 but significantly scaled down to approximately 1 million parameters for educational purposes and fast training on consumer hardware (Mac M1).

## File Structure

- `src/model.py`: Contains the PyTorch definition of the Transformer.
- `src/train.py`: Script to train the model on the dataset.
- `src/generate.py`: Script to chat with the trained model.
- `data/`: Contains the training data (`input.txt`) and model artifacts (`ckpt.pt`, `meta.pkl`).
- `logs/`: Contains execution logs.

## Model Architecture: MicroGPT

The model consists of a stack of **Transformer Blocks**.

**Hyperparameters:**

- **Parameters**: ~1.18 Million
- **Layers ($n\_layer$)**: 6
- **Embedding Dim ($n\_embd$)**: 128
- **Heads ($n\_head$)**: 4
- **Context Window**: 128 tokens

### Components Explained

#### 1. Embeddings

The model takes text indices (integers) as input.

- **Token Embeddings**: Converts each character ID into a vector of size 128.
- **Position Embeddings**: Since the Transformer has no inherent sense of order (unlike RNNs), we add a vector representing the position (0, 1, 2...) to the token embedding.

#### 2. Self-Attention (`MultiHeadAttention`)

**This is the core of the Transformer.**
Attention allows the model to look at other tokens in the sequence to gather context.

- **Query, Key, Value**: Every token emits three vectors:
  - **Query (Q)**: What am I looking for?
  - **Key (K)**: What do I contain?
  - **Value (V)**: What information do I pass on if matched?
- **The specific calculation**:
  $$ Attention(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V $$
  By multiplying $Q$ and $K$, we get a score (affinity) of how much one token cares about another. We use this score to take a weighted average of the $V$ vectors.
- **Masking**: Since this is a decoder model (like GPT), a token at position $t$ is NOT allowed to see tokens at position $t+1$. We enforce this with a lower-triangular mask (set to `-inf` before softmax).

#### 3. Feed Forward Network (`FeedForward`)

After aggregating information via Attention, each token processes this information individually through a small neural network (Linear -> ReLU -> Linear). This adds non-linearity and computation capacity.

#### 4. Layer Normalization (`LayerNorm`)

Applied before each sub-layer (Attention and FeedForward) to stabilize training.

#### 5. Residual Connections

The input to a layer is added to its output ($x = x + layer(x)$). This allows gradients to flow easily through the network, enabling deep models to train.

## Training Details

- **Optimizer**: AdamW.
- **Loss Function**: Cross Entropy Loss (predicting the next character).
- **Device**: MPS (Metal Performance Shaders) on macOS for GPU acceleration.
