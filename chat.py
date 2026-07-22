import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken

# --- THE 124M PARAMETER BRAIN ARCHITECTURE (Must match exactly!) ---
n_embd = 768
n_head = 12
n_layer = 12
block_size = 512
dropout = 0.2

# Initialize the exact same pro tokenizer
enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab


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


# --- THE SWIGLU UPGRADE ---
class SwiGLU(nn.Module):
    def forward(self, x):
        # Splits the tensor in half, applies activation to one, multiplies by the other
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x

class FeedForward(nn.Module):
    def __init__(self, n_embd):  # <-- Make sure 'n_embd' is exactly here!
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
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, None


# --- ENGINE LOAD ---
CHECKPOINT_PATH = "gpt2_class_weights.pth"
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

try:
    model = RawLanguageModel(vocab_size)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
except FileNotFoundError:
    print(f"❌ Could not find {CHECKPOINT_PATH}. Let the training run hit at least Step 0 to save the first weights!")
    exit()


@torch.no_grad()
def generate_instruct(model, user_prompt, max_new_tokens=200, temperature=0.3, top_k=15):
    formatted_prompt = f"You are a strict Python programming expert. Write clean code.\n[USER]\n{user_prompt.strip()}\n[AI]\n"

    # Use tiktoken's encode instead of custom one
    context = torch.tensor([enc.encode(formatted_prompt, allowed_special="all")], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        idx_cond = context[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        context = torch.cat((context, idx_next), dim=1)

        # Check for the custom stop tag using tiktoken decode
        recent_text = enc.decode(context[0].tolist()[-10:])
        if "<|END|>" in recent_text:
            break

    full_output = enc.decode(context[0].tolist())

    # --- DEBUG: Print the raw, unfiltered output ---
    print("\n[RAW BRAIN OUTPUT]:", repr(full_output))

    # More forgiving extraction logic
    if "[AI]" in full_output:
        ai_response = full_output.split("[AI]")[-1].split("<|END|>")[0]
    else:
        ai_response = full_output  # Fallback if it hallucinates the formatting

    return ai_response


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🚀 SPARKY 124M (GPT-2 CLASS INSTRUCT): ONLINE 🚀")
    print("=" * 50)

    while True:
        user_prompt = input("\nYou> ")
        if user_prompt.lower() == 'quit':
            break
        print("-" * 50)
        output = generate_instruct(model, user_prompt)
        print("Sparky 124M> " + output.strip())
        print("-" * 50)