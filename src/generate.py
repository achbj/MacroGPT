
import torch
import pickle
import os
import sys
from model import MicroGPT
from logger import setup_logger

logger = setup_logger()

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
CKPT_PATH = os.path.join('data', 'ckpt.pt')
META_PATH = os.path.join('data', 'meta.pkl')

def load_stuff():
    if not os.path.exists(CKPT_PATH) or not os.path.exists(META_PATH):
        print("Error: Model checkpoint or meta file not found. Have you trained the model?")
        sys.exit(1)

    with open(META_PATH, 'rb') as f:
        meta = pickle.load(f)
    
    stoi = meta['stoi']
    itos = meta['itos']
    vocab_size = meta['vocab_size']
    block_size = meta['block_size']
    



    # Needs to match train.py configs
    n_embd = 288
    n_head = 8
    n_layer = 8
    dropout = 0.1

    model = MicroGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    return model, stoi, itos, block_size

def encode(s, stoi):
    return [stoi[c] for c in s]

def decode(l, itos):
    return ''.join([itos[i] for i in l])

def chat():
    model, stoi, itos, block_size = load_stuff()
    print(f"Loaded model on {DEVICE}. Type 'quit' to exit.")
    print("-" * 50)

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            break
        
        # Format input to look like the training data
        prompt = f"User: {user_input}\nBot:"
        context = torch.tensor(encode(prompt, stoi), dtype=torch.long, device=DEVICE).unsqueeze(0)
        
        # Generate
        # We generate token by token to check for stop conditions
        generated_text = ""
        full_context = context

        print("Bot: ", end="", flush=True)
        
        for _ in range(200): # max new tokens
            # crop to block context
            idx_cond = full_context[:, -block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]
            probs = torch.nn.functional.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
            char = decode([idx_next.item()], itos)
            print(char, end="", flush=True)
            generated_text += char
            full_context = torch.cat((full_context, idx_next), dim=1)

            # Stop condition: if it generates a newline or suggests the user is talking again
            if '\n' in char or "User:" in generated_text:
                break
        print("\n" + "-" * 50)

if __name__ == "__main__":
    chat()
