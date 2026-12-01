import math
import torch
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    TODO 1: Implement Scaled Dot-Product Attention.
    Args:
        q: Query tensor of shape (seq_len, d_k)
        k: Key tensor of shape (seq_len, d_k)
        v: Value tensor of shape (seq_len, d_v)
    Returns:
        output: Contextualized token representations of shape (seq_len, d_v)
        attention_weights: Probability matrix of shape (seq_len, seq_len)
    """
    # Your code here:
    # 1. Compute raw scores: (Q @ K^T) / sqrt(d_k)
    # 2. Apply softmax along the last dimension (dim=-1) to get attention_weights
    # 3. Multiply attention_weights by V to get contextualized output

    d_k = q.size(-1)

    # 1. Compute raw alignment scores: (seq_len, d_k) @ (d_k, seq_len) -> (seq_len, seq_len)
    scores = torch.matmul(q, k.transpose(-2, -1))

    # 2. Scale by sqrt(d_k) to keep gradients stable
    scaled_scores = scores / math.sqrt(d_k)

    # 3. Convert scores into probabilities across the key dimension (dim=-1)
    attention_weights = F.softmax(scaled_scores, dim=-1)

    # 4. Compute weighted sum of Values: (seq_len, seq_len) @ (seq_len, d_v) -> (seq_len, d_v)
    output = torch.matmul(attention_weights, v)

    # raise NotImplementedError
    return output, attention_weights


class SingleAttentionHead:
    def __init__(self, d_model: int, d_k: int) -> None:
        self.d_k = d_k
        # Weight matrices mapping d_model -> d_k
        self.w_q = torch.zeros((d_model, d_k))
        self.w_k = torch.zeros((d_model, d_k))
        self.w_v = torch.zeros((d_model, d_k))



    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        TODO 2: Project input X into Q, K, V and run scaled_dot_product_attention.
        Args:
            x: Input embeddings of shape (seq_len, d_model)
        """
        # Your code here
        # Project input x: (seq_len, d_model) @ (d_model, d_k) -> (seq_len, d_k)
        q = torch.matmul(x, self.w_q)
        k = torch.matmul(x, self.w_k)
        v = torch.matmul(x, self.w_v)

        # Compute scaled dot-product attention
        output, attention_weights = scaled_dot_product_attention(q, k, v)

        # raise NotImplementedError
        return output, attention_weights


def run_winograd_experiment() -> None:
    # 4-dimensional handcrafted semantic space:
    # dim 0: is_large_entity | dim 1: is_small_entity | dim 2: seeks_large | dim 3: seeks_small
    vocab_embeddings: dict[str, list[float]] = {
        "the":      [0.0, 0.0, 0.0, 0.0],
        "trophy":   [1.0, 0.0, 0.0, 0.0],  # Large entity
        "suitcase": [0.0, 1.0, 0.0, 0.0],  # Small/constrained container
        "was":      [0.0, 0.0, 0.0, 0.0],
        "too":      [0.0, 0.0, 0.0, 0.0],
        "it_big":   [0.0, 0.0, 1.0, 0.0],  # "it" contextualized by "big"
        "it_small": [0.0, 0.0, 0.0, 1.0],  # "it" contextualized by "small"
    }

    head = SingleAttentionHead(d_model=4, d_k=2)

    # Configure W_Q so "seeks_large" (dim 2) maps to Query dim 0, "seeks_small" (dim 3) to Query dim 1
    head.w_q[2, 0] = 3.0
    head.w_q[3, 1] = 3.0

    # Configure W_K so "is_large_entity" (dim 0) maps to Key dim 0, "is_small_entity" (dim 1) to Key dim 1
    head.w_k[0, 0] = 3.0
    head.w_k[1, 1] = 3.0

    # Identity-like projection for Values (first 2 dims)
    head.w_v[0, 0] = 1.0
    head.w_v[1, 1] = 1.0

    sentences = {
        "Sentence A (...because it was too BIG)": ["the", "trophy", "the", "suitcase", "it_big"],
        "Sentence B (...because it was too SMALL)": ["the", "trophy", "the", "suitcase", "it_small"],
    }

    for label, tokens in sentences.items():
        x = torch.tensor([vocab_embeddings[t] for t in tokens], dtype=torch.float32)
        output, attn_weights = head.forward(x)

        # Inspect the last row of attn_weights (how much attention "it" pays to every word)
        it_attention = attn_weights[-1]
        print(f"\n{label}")
        for tok, weight in zip(tokens, it_attention.tolist()):
            print(f"  'it' -> '{tok:<8}': {weight:.4f}")
        print(f"  Updated 'it' value vector: {output[-1].tolist()}")


if __name__ == "__main__":
    run_winograd_experiment()
