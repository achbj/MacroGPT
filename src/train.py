
import os
import torch
import torch.optim as optim
import pickle
from model import MicroGPT
from logger import setup_logger

# --- Configuration ---



BATCH_SIZE = 32
BLOCK_SIZE = 512 # Increased context for stories
MAX_ITERS = 5000 # More steps for larger model/data
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
EVAL_ITERS = 200
N_EMBD = 288 # ~10M params target
N_HEAD = 8 # 288 / 36 = 8 heads
N_LAYER = 8
DROPOUT = 0.1

logger = setup_logger()
logger.info(f"Using device: {DEVICE}")

# --- Data Loading ---
logger.info("Loading data...")
with open(os.path.join('data', 'input.txt'), 'r', encoding='utf-8') as f:
    text = f.read()

# Tokenizer
chars = sorted(list(set(text)))
vocab_size = len(chars)
logger.info(f"Vocabulary Size: {vocab_size}")
logger.info(f"Characters: {''.join(chars)}")

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Save tokenizer for inference
with open(os.path.join('data', 'meta.pkl'), 'wb') as f:
    pickle.dump({'stoi': stoi, 'itos': itos, 'vocab_size': vocab_size, 'block_size': BLOCK_SIZE}, f)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]
logger.info(f"Training data size: {len(train_data)}")
logger.info(f"Validation data size: {len(val_data)}")

# --- Helpers ---
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# --- Training ---
logger.info("Initializing model...")
model = MicroGPT(vocab_size, N_EMBD, N_HEAD, N_LAYER, BLOCK_SIZE, DROPOUT)
m = model.to(DEVICE)

# Calculate parameters
n_params = sum(p.numel() for p in m.parameters())
logger.info(f"Model Parameters: {n_params/1e6:.2f}M")
if not (0.8 <= n_params/1e6 <= 1.5):
    logger.warning("Parameter count is outside the approximate 1M target! Adjust N_EMBD or N_LAYER.")

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

logger.info("Starting training...")
for iter in range(MAX_ITERS):
    

    if iter % EVAL_INTERVAL == 0 or iter == MAX_ITERS - 1:
        losses = estimate_loss(model)
        logger.info(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        torch.save(model.state_dict(), os.path.join('data', 'ckpt.pt'))
        logger.info(f"Checkpoint saved at step {iter}")

    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

logger.info("Training complete.")

# Save model
torch.save(model.state_dict(), os.path.join('data', 'ckpt.pt'))
logger.info("Model saved to data/ckpt.pt")
