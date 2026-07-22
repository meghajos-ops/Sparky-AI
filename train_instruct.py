import torch
import torch.nn as nn
from torch.nn import functional as F
import time
import os  # <-- Required for checking if a checkpoint exists!

# Import your existing tokenizer!

# --- HYPERPARAMETERS ---
batch_size = 32
block_size = 256
max_iters = 5000
eval_interval = 250  # Check loss, save, and print ETA every 250 steps
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

# Architecture sizes (Must match Sparky's brain!)
n_embd = 384
n_head = 8
n_layer = 8
dropout = 0.3

print(f"🚀 Firing up Instruct Training on device: {device}")

# --- LOAD THE NEW INSTRUCTION DATASET ---
print("📚 Loading instruction_data.txt...")
try:
    with open('instruction_data.txt', 'r', encoding='utf-8') as f:
        text = f.read()
except FileNotFoundError:
    print("❌ ERROR: Could not find 'instruction_data.txt'. Did you run build_dataset.py?")
    exit()

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


# --- YOUR NEURAL NETWORK ARCHITECTURE ---
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        weights = q @ k.transpose(-2, -1) * (C ** -0.5)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        v = self.value(x)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class RawLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss


# --- THE TRAINING LOOP WITH RESUME, AUTO-SAVE, AND ETA ---
if __name__ == "__main__":
    model = RawLanguageModel(vocab_size)

    # 🔄 THE RESUME LOGIC 🔄
    CHECKPOINT_PATH = 'instruct_ai_weights.pth'
    if os.path.exists(CHECKPOINT_PATH):
        print(f"🔄 Found an existing brain! Loading {CHECKPOINT_PATH} to get even smarter...")
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    else:
        print("🐣 No existing brain found. Starting fresh from scratch!")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print("🧠 Starting Instruction Fine-Tuning. This teaches the AI to obey commands...")

    # Start the stopwatch!
    start_time = time.time()

    for iter in range(max_iters):
        # Every 250 steps, check loss, save, and print ETA
        if iter % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                losses = torch.zeros(200)
                for k in range(200):
                    X, Y = get_batch('val')
                    logits, loss = model(X, Y)
                    losses[k] = loss.item()

            val_loss = losses.mean()
            print(f"\n--- Step {iter} / {max_iters} ---")
            print(f"📉 Validation Loss: {val_loss:.4f}")

            # --- AUTO-SAVE CHECKPOINT ---
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print("💾 Checkpoint saved safely to disk!")

            # --- ETA CALCULATOR ---
            if iter > 0:
                elapsed_time = time.time() - start_time
                steps_per_sec = iter / elapsed_time
                remaining_steps = max_iters - iter
                eta_seconds = remaining_steps / steps_per_sec

                eta_hours = int(eta_seconds // 3600)
                eta_minutes = int((eta_seconds % 3600) // 60)
                print(f"⏳ ETA: {eta_hours} hours and {eta_minutes} minutes remaining.")

            model.train()

        # Grab a batch of data and train
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Final save just in case
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"🎉 Training Complete! Final brain saved as '{CHECKPOINT_PATH}'")