import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Toy Dataset: Tricky reviews with negations ("not") and contrasts ("but")
# Label: 1 = Positive, 0 = Negative
TRAIN_DATA: list[tuple[str, int]] = [
    # Direct positives & negatives
    ("great product works fast", 1),
    ("terrible product works slow", 0),
    ("good quality love it", 1),
    ("bad quality hate it", 0),
    ("amazing battery fast shipping", 1),
    ("broken battery slow shipping", 0),
    # Minimal-pair negations (forces model to learn "not" flips meaning!)
    ("not great works slow", 0),
    ("not terrible works fast", 1),
    ("not good completely broken", 0),
    ("not bad actually good", 1),
    ("not amazing waste of money", 0),
    ("not broken actually great", 1),
    # Contrast clauses ("but" shifts focus to second half)
    ("slow delivery but product is great", 1),
    ("fast delivery but product is terrible", 0),
    ("looks bad but works amazing", 1),
    ("looks good but works terribly", 0),
]

TEST_REVIEWS: list[str] = [
    "not great very slow",
    "not terrible actually good",
    "looks terrible but works great",
    "looks great but works broken",
]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        TODO 1: Implement batched Multi-Head Self-Attention.
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        Returns:
            out: Tensor of shape (batch_size, seq_len, d_model)
            attn_weights: Tensor of shape (batch_size, num_heads, seq_len, seq_len)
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

        # Step 3: Compute scaled dot-product attention across the last two dims
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = F.softmax(scores, dim=-1)
        context = attn_weights @ v

        # Step 4: Transpose & reshape context back to (batch_size, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Step 5: Pass through self.w_o and return (out, attn_weights)
        out = self.w_o(context)
        return out, attn_weights


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.mha = MultiHeadSelfAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)


    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
        Returns:
            x: Contextualized output tensor of shape (batch_size, seq_len, d_model)
            attn_weights: Attention matrix of shape (batch_size, num_heads, seq_len, seq_len)
        """
        # 1. Multi-Head Self-Attention -> Add & Norm
        attn_out, attn_weights = self.mha(x)
        x = self.norm1(x + attn_out)

        # 2. Feed-Forward Network -> Add & Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x, attn_weights


class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, d_model: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # Learned positional embeddings (common alternative to fixed sinusoids)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.encoder = TransformerEncoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_model * 2)
        self.classifier = nn.Linear(d_model, 2)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x, attn_weights = self.encoder(x)
        # Pool across sequence after contextualization, then classify
        pooled = x.mean(dim=1)
        logits = self.classifier(pooled)
        return logits, attn_weights


def build_vocab_and_encode(
    texts: list[str], vocab: dict[str, int] | None = None, max_len: int = 8
) -> tuple[torch.Tensor, dict[str, int]]:
    if vocab is None:
        words = sorted({w for text in texts for w in text.lower().split()})
        vocab = {"<PAD>": 0, "<UNK>": 1} | {w: i + 2 for i, w in enumerate(words)}

    encoded: list[list[int]] = []
    for text in texts:
        ids = [vocab.get(w, vocab["<UNK>"]) for w in text.lower().split()[:max_len]]
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
        encoded.append(ids)
    return torch.tensor(encoded, dtype=torch.long), vocab


def train_and_evaluate() -> None:
    torch.manual_seed(42)
    texts = [t for t, _ in TRAIN_DATA]
    labels = torch.tensor([y for _, y in TRAIN_DATA], dtype=torch.long)
    x_train, vocab = build_vocab_and_encode(texts, max_len=8)

    model = SentimentTransformer(vocab_size=len(vocab), max_len=8, d_model=32, num_heads=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(x_train)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        if epoch % 25 == 0:
            preds = logits.argmax(dim=-1)
            acc = (preds == labels).float().mean().item()
            print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | Train Acc: {acc:.2%}")

    print("\n--- Testing on Unseen Tricky Reviews ---")
    model.eval()
    x_test, _ = build_vocab_and_encode(TEST_REVIEWS, vocab=vocab, max_len=8)
    with torch.no_grad():
        logits, _ = model(x_test)
        probs = F.softmax(logits, dim=-1)
        for review, prob in zip(TEST_REVIEWS, probs):
            label = "POSITIVE" if prob[1] > prob[0] else "NEGATIVE"
            conf = max(prob[0].item(), prob[1].item())
            print(f"Review: '{review:<30}' -> {label} ({conf:.2%})")


if __name__ == "__main__":
    train_and_evaluate()
