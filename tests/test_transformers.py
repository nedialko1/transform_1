import numpy as np
import torch

from src.m1_embeddings.semantic_router import MiniEmbedder, cosine_similarity
from src.m2_attention.pronoun_resolver import SingleAttentionHead, scaled_dot_product_attention
from src.m3_encoder_block.sentiment_classifier import SentimentTransformer
from src.m4_decoder_gpt.mini_sql_gpt import CausalSelfAttention, MiniSQLGPT
from src.m5_production_llm.kv_cache_and_lora import CachedCausalSelfAttention, apply_lora_to_gpt


def test_m1_positional_encoding_and_similarity() -> None:
    embedder = MiniEmbedder(vocab=["alpha", "beta", "gamma"], d_model=16)
    pe = embedder.get_positional_encoding(seq_len=5)
    assert pe.shape == (5, 16)
    assert not np.allclose(pe[0], pe[1]), "Distinct positions must have distinct encodings"

    vec = np.array([1.0, 2.0, 3.0])
    assert np.isclose(cosine_similarity(vec, vec), 1.0)
    assert np.isclose(cosine_similarity(vec, -vec), -1.0)


def test_m2_attention_probabilities_sum_to_one() -> None:
    q = torch.randn(4, 8)
    k = torch.randn(4, 8)
    v = torch.randn(4, 8)
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (4, 8)
    assert weights.shape == (4, 4)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_m3_encoder_gradient_flow() -> None:
    model = SentimentTransformer(vocab_size=20, max_len=6, d_model=16, num_heads=4)
    x = torch.randint(0, 20, (2, 6))
    logits, attn = model(x)
    assert logits.shape == (2, 2)
    assert attn.shape == (2, 4, 6, 6)
    logits.sum().backward()
    assert model.token_emb.weight.grad is not None


def test_m4_causal_mask_prevents_future_leakage() -> None:
    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=16, num_heads=2, max_len=8)
    attn.eval()
    x1 = torch.randn(1, 5, 16)
    x2 = x1.clone()
    x2[:, 4, :] += 99.0  # Perturb only the last token

    with torch.no_grad():
        out1 = attn(x1)
        out2 = attn(x2)

    # First 4 positions must be 100% invariant to changes at position 4
    assert torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-6)


def test_m5_kv_cache_and_lora() -> None:
    torch.manual_seed(1)
    cached_attn = CachedCausalSelfAttention(d_model=16, num_heads=2)
    cached_attn.eval()
    x = torch.randn(1, 4, 16)

    with torch.no_grad():
        full_out, _ = cached_attn(x)
        past = None
        step_outs = []
        for i in range(4):
            o, past = cached_attn(x[:, i : i + 1, :], past_kv=past)
            step_outs.append(o)
        inc_out = torch.cat(step_outs, dim=1)

    assert torch.allclose(full_out, inc_out, atol=1e-6)

    gpt = MiniSQLGPT(vocab_size=30, max_len=12, d_model=16, num_heads=2, num_layers=1)
    trainable = apply_lora_to_gpt(gpt, rank=2, alpha=4.0)
    assert trainable > 0
    assert gpt.token_emb.weight.requires_grad is False
