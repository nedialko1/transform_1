import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Toy Domain: Prompt -> SQL Query pairs
SQL_CORPUS: list[str] = [
    "all users -> SELECT * FROM users ;",
    "active users -> SELECT id , name FROM users WHERE active = 1 ;",
    "count orders -> SELECT COUNT ( * ) FROM orders ;",
    "recent orders -> SELECT id , total FROM orders ORDER BY created_at DESC ;",
    "paid orders -> SELECT * FROM orders WHERE status = 'paid' ;",
    "admin users -> SELECT name , email FROM users WHERE role = 'admin' ;",
    "expensive products -> SELECT name , price FROM products WHERE price > 100 ;",
    "all products -> SELECT * FROM products ;",
]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_len: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        # Register lower-triangular causal mask as a non-trainable buffer
        mask = torch.tril(torch.ones(max_len, max_len))
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Causal Multi-Head Self-Attention.
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        Returns:
            out: Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Step 1: Project x with w_q, w_k, w_v -> shape (batch_size, seq_len, d_model)
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # Step 2: Reshape & transpose to (batch_size, num_heads, seq_len, d_k)
        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Step 3: Compute scaled dot-product attention with causal masking
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(self.causal_mask[:seq_len, :seq_len] == 0, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        context = attn_weights @ v

        # Step 4: Transpose & reshape context back to (batch_size, seq_len, d_model)
        batch_size, seq_len, d_model = x.shape
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        # Step 5: Pass through self.w_o and return out
        out = self.w_o(context)
        return out


class GPTBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_len: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(d_model, num_heads, max_len)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LayerNorm style (used in GPT-2/GPT-3 for cleaner gradient flow)
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniSQLGPT(nn.Module):
    def __init__(
        self, vocab_size: int, max_len: int = 24, d_model: int = 32, num_heads: int = 4, num_layers: int = 2
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [GPTBlock(d_model, num_heads, d_ff=d_model * 2, max_len=max_len) for _ in range(num_layers)]
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        return self.lm_head(x)  # (batch_size, seq_len, vocab_size)

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, eos_id: int, temperature: float = 0.2
    ) -> torch.Tensor:
        """
        Autoregressive generation loop.
        Args:
            idx: Conditioning token IDs of shape (1, seq_len)
            max_new_tokens: Max tokens to append
            eos_id: Token ID for ';' (stop early when generated)
            temperature: Scaling factor for logits before softmax
        Returns:
            Extended sequence tensor of shape (1, seq_len + generated_len)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # 1. Crop idx to the last self.max_len tokens if needed
            idx_cond = idx[:, -self.max_len:]

            # 2. Forward pass to get logits -> take only the LAST time step: (1, vocab_size)
            logits = self(idx_cond)
            logits = logits[:, -1, :]

            # 3. Scale by temperature and apply F.softmax
            scaled_logits = logits / max(temperature, 1e-5)
            probs = F.softmax(scaled_logits, dim=-1)

            # 4. Sample next token: shape (1, 1)
            next_id = torch.multinomial(probs, num_samples=1)

            # 5. Append next_id to idx
            idx = torch.cat([idx, next_id], dim=1)

            # 6. Break if end-of-sequence token ';' is generated
            if next_id.item() == eos_id:
                break

        return idx



def main() -> None:
    torch.manual_seed(42)
    # Build vocabulary
    tokens = sorted({tok for line in SQL_CORPUS for tok in line.split()})
    vocab = {"<PAD>": 0, "<EOS>": 1} | {t: i + 2 for i, t in enumerate(tokens)}
    inv_vocab = {i: t for t, i in vocab.items()}
    max_len = 20

    # Prepare padded training sequences
    sequences: list[list[int]] = []
    for line in SQL_CORPUS:
        ids = [vocab[t] for t in line.split()] + [vocab["<EOS>"]]
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
        sequences.append(ids[:max_len])
    data = torch.tensor(sequences, dtype=torch.long)

    # Shifted inputs and targets for next-token prediction
    x_train = data[:, :-1]
    y_train = data[:, 1:]

    model = MiniSQLGPT(vocab_size=len(vocab), max_len=max_len, d_model=32, num_heads=4, num_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)

    for epoch in range(1, 251):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)  # (B, T, V)
        loss = F.cross_entropy(
            logits.reshape(-1, len(vocab)),
            y_train.reshape(-1),
            ignore_index=vocab["<PAD>"],
        )
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            print(f"Epoch {epoch:3d} | Next-Token Loss: {loss.item():.4f}")

    print("\n--- Generating SQL Queries ---")
    prompts = ["active users ->", "paid orders ->", "expensive products ->", "all users ->"]
    for prompt in prompts:
        prompt_ids = torch.tensor([[vocab[t] for t in prompt.split()]], dtype=torch.long)
        out_ids = model.generate(prompt_ids, max_new_tokens=15, eos_id=vocab["<EOS>"], temperature=0.1)
        generated_tokens = [inv_vocab[i] for i in out_ids[0].tolist() if i not in (vocab["<PAD>"], vocab["<EOS>"])]
        print(f"Prompt: '{prompt}'\n  SQL: {' '.join(generated_tokens)}\n")


if __name__ == "__main__":
    main()
