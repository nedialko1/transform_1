import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.m4_decoder_gpt.mini_sql_gpt import SQL_CORPUS, MiniSQLGPT


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear layer with trainable low-rank matrices A and B."""

    def __init__(self, base_layer: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        # Freeze original pretrained weights
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.scaling = alpha / rank

        # A initialized with small Gaussian noise; B initialized to zeros so delta_W = 0 at start
        self.lora_a = nn.Parameter(torch.randn(in_features, rank) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return frozen base output + scaled low-rank adaptation:
            base_layer(x) + (x @ lora_a @ lora_b) * scaling
        """
        base_out = self.base_layer(x)
        lora_out = (x @ self.lora_a @ self.lora_b) * self.scaling
        return base_out + lora_out


def apply_lora_to_gpt(model: MiniSQLGPT, rank: int = 4, alpha: float = 8.0) -> int:
    """Replaces w_q and w_v in every GPT block with LoRALinear and returns trainable param count."""
    for param in model.parameters():
        param.requires_grad = False

    for block in model.blocks:
        block.attn.w_q = LoRALinear(block.attn.w_q, rank=rank, alpha=alpha)
        block.attn.w_v = LoRALinear(block.attn.w_v, rank=rank, alpha=alpha)

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CachedCausalSelfAttention(nn.Module):
    """Causal Self-Attention supporting incremental KV-Cache decoding."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Compute attention using cached past Keys and Values.
        Args:
            x: New token embeddings of shape (B, T_new, d_model)
            past_kv: Optional tuple (k_past, v_past), each of shape (B, num_heads, T_past, d_k)
        Returns:
            out: Tensor of shape (B, T_new, d_model)
            present_kv: Updated tuple (k_total, v_total) of shape (B, num_heads, T_past + T_new, d_k)
        """
        batch_size, t_new, d_model = x.shape

        # 1. Project x into q, k, v and reshape to (B, num_heads, T_new, d_k)
        q = self.w_q(x).view(batch_size, t_new, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, t_new, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, t_new, self.num_heads, self.d_k).transpose(1, 2)

        # 2. Concatenate past_kv along the sequence dimension (dim=2) if available
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # 3. Save present_kv = (k, v)
        present_kv = (k, v)

        # 4. Compute scaled dot-product scores: (B, num_heads, t_new, total_len)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 5. Apply causal mask only during prefill (t_new > 1)
        if t_new > 1:
            total_len = k.size(2)
            t_past = total_len - t_new
            """
            mask = torch.tril(
                torch.ones(total_len, total_len, device=scores.device, dtype=torch.bool)
            )[t_past:total_len, :total_len]
            scores = scores.masked_fill(~mask, float("-inf"))
            """
            mask =  torch.triu(torch.ones((t_new, total_len), device=scores.device, dtype=torch.bool),
                               diagonal=total_len - t_new + 1)
            scores = scores.masked_fill(mask, float("-inf"))

        # 6. Softmax -> weighted sum with v -> reshape to (B, t_new, d_model) -> w_o
        attn_weights = F.softmax(scores, dim=-1)
        context = attn_weights @ v
        context = context.transpose(1, 2).contiguous().view(batch_size, t_new, d_model)
        out = self.w_o(context)

        return out, present_kv


def verify_kv_cache_equivalence() -> None:
    """Proves incremental KV-cached decoding produces the exact same tensor as full-sequence forward."""
    torch.manual_seed(7)
    d_model, num_heads, seq_len = 32, 4, 10
    attn = CachedCausalSelfAttention(d_model, num_heads)
    attn.eval()

    x_full = torch.randn(1, seq_len, d_model)

    with torch.no_grad():
        # 1. Full forward pass in one shot
        out_full, _ = attn(x_full, past_kv=None)

        # 2. Token-by-token incremental forward pass using KV cache
        past_kv = None
        incremental_outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            token_t = x_full[:, t : t + 1, :]
            out_t, past_kv = attn(token_t, past_kv=past_kv)
            incremental_outputs.append(out_t)
        out_cached = torch.cat(incremental_outputs, dim=1)

    max_diff = (out_full - out_cached).abs().max().item()
    print(f"KV-Cache Max Numerical Difference vs Full Pass: {max_diff:.2e}")
    assert max_diff < 1e-6, "KV-Cache output diverged from full pass!"


def run_lora_experiment() -> None:
    torch.manual_seed(42)
    base_model = MiniSQLGPT(vocab_size=50, max_len=24, d_model=64, num_heads=4, num_layers=2)
    total_params = sum(p.numel() for p in base_model.parameters())
    trainable_lora = apply_lora_to_gpt(base_model, rank=4, alpha=8.0)

    print(f"Total Model Parameters:     {total_params:,}")
    print(f"Trainable LoRA Parameters:  {trainable_lora:,} ({trainable_lora / total_params:.1%} of base)")

    # Quick adaptation step on a new SQL schema ("SELECT * FROM shipments ;")
    optimizer = torch.optim.AdamW([p for p in base_model.parameters() if p.requires_grad], lr=0.01)
    dummy_x = torch.randint(2, 50, (4, 12))
    dummy_y = torch.randint(2, 50, (4, 12))

    optimizer.zero_grad()
    logits = base_model(dummy_x)
    loss = F.cross_entropy(logits.reshape(-1, 50), dummy_y.reshape(-1))
    loss.backward()
    optimizer.step()

    # Verify frozen base weights did not receive gradients
    for block in base_model.blocks:
        assert block.attn.w_q.base_layer.weight.grad is None, "Base weight was not frozen!"
        assert block.attn.w_q.lora_a.grad is not None, "LoRA A matrix did not receive gradients!"
    print("LoRA Gradient Verification: Passed (base frozen, adapters updated).")


if __name__ == "__main__":
    verify_kv_cache_equivalence()
    run_lora_experiment()
