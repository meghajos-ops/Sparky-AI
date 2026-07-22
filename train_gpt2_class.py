import os
import time
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# --- 1. THE PRO TOKENIZER ---
print("🔍 Initializing Tiktoken (BPE)...")
enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab

# --- 2. HARDWARE DETECTOR & HYPERPARAMETERS ---
if torch.cuda.is_available():
    device = "cuda"
    batch_size = 16  # Cloud GPUs (T4/L4/A100) have memory for larger batches
elif torch.backends.mps.is_available():
    device = "mps"
    batch_size = 2  # Keeps Mac RAM usage stable
else:
    device = "cpu"
    batch_size = 2

block_size = 512  # Context length (512 tokens)
max_iters = 5000
eval_interval = 250
learning_rate = 3e-4

# The 124-Million Parameter Brain Architecture
n_embd = 768
n_head = 12
n_layer = 12
dropout = 0.3

# Overfitting Stopper Config
patience = 3
patience_counter = 0
best_val_loss = float("inf")

print(f"🚀 Firing up GPT-2 Class Training on device: {device.upper()}")
print(f"⚙️ Configured batch size: {batch_size}")

# --- 3. LOAD THE DATASET ---
print("📚 Loading and encoding instruction_data.txt with BPE...")
try:
    with open("instruction_data.txt", "r", encoding="utf-8") as f:
        text = f.read()
except FileNotFoundError:
    print("❌ ERROR: Could not find 'instruction_data.txt'.")
    exit()

# Encode the entire dataset using tiktoken
raw_data = enc.encode(text, allowed_special="all")
data = torch.tensor(raw_data, dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

print(f"📊 Dataset compressed into {len(data):,} tokens.")


def get_batch(split):
    data_split = train_data if split == "train" else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i : i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


# --- 4. NEURAL NETWORK ARCHITECTURE ---
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size))
        )
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        # Scaled dot-product attention using head_size (dim per head)
        weights = q @ k.transpose(-2, -1) * (self.head_size**-0.5)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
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


class SwiGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.w1 = nn.Linear(n_embd, 8 * n_embd)
        self.swiglu = SwiGLU()
        self.w2 = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.w1(x)
        x = self.swiglu(x)
        x = self.w2(x)
        return self.dropout(x)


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
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )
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


# --- 5. EVALUATION FUNCTION ---
@torch.no_grad()
def estimate_val_loss(model):
    model.eval()
    losses = torch.zeros(20)
    for k in range(20):
        X, Y = get_batch("val")
        _, loss = model(X, Y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


# --- 6. THE TRAINING LOOP ---
if __name__ == "__main__":
    model = RawLanguageModel(vocab_size)

    CHECKPOINT_PATH = "gpt2_class_weights.pth"
    if os.path.exists(CHECKPOINT_PATH):
        print(
            f"🔄 Loading existing 124M parameter brain from {CHECKPOINT_PATH}..."
        )
        model.load_state_dict(
            torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        )
        model.to(device)
        best_val_loss = estimate_val_loss(model)
        print(
            f"🎯 Loaded existing model with baseline Val Loss: {best_val_loss:.4f}"
        )
    else:
        print("🐣 No existing brain found. Initializing 124 million parameters...")
        model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print("🧠 Starting Heavyweight Training...")
    start_time = time.time()

    for iter in range(max_iters):
        if iter % eval_interval == 0:
            val_loss = estimate_val_loss(model)
            print(f"\n--- Step {iter} / {max_iters} ---")
            print(f"📉 Validation Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), CHECKPOINT_PATH)
                print("💾 Brain improved! Saved 'gpt2_class_weights.pth'.")
            else:
                patience_counter += 1
                print(
                    f"⚠️ No improvement. Overfit warning: {patience_counter}/{patience}"
                )
                if patience_counter >= patience:
                    print(
                        f"\n🛑 OVERFITTING DETECTED! Stopping early at step {iter}."
                    )
                    break

            if iter > 0:
                elapsed_time = time.time() - start_time
                steps_per_sec = iter / elapsed_time
                remaining_steps = max_iters - iter
                eta_seconds = remaining_steps / steps_per_sec
                eta_hours = int(eta_seconds // 3600)
                eta_minutes = int((eta_seconds % 3600) // 60)
                print(f"⏳ ETA: {eta_hours} hours and {eta_minutes} minutes.")

        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("🎉 Pipeline run closed.")