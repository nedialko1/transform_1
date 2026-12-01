# Verification Suite (`test_transformers.py`)

End-to-end `pytest` suite validating mathematical invariants, tensor shapes, gradient flow, causal isolation, and cache equivalence across all five modules.

## Test Coverage & Invariant Map

```mermaid
flowchart TD
    T["pytest -v (tests/test_transformers.py)"] --> T1["test_m1_positional_encoding_and_similarity()"]
    T --> T2["test_m2_attention_probabilities_sum_to_one()"]
    T --> T3["test_m3_encoder_gradient_flow()"]
    T --> T4["test_m4_causal_mask_prevents_future_leakage()"]
    T --> T5["test_m5_kv_cache_and_lora()"]

    T1 --> M1["MiniEmbedder(d_model=16)<br/>Asserts PE shape (5, 16), row uniqueness & cosine bounds [-1, 1]"]
    T2 --> M2["scaled_dot_product_attention(q, k, v)<br/>Asserts softmax rows sum to 1.0 (atol=1e-5)"]
    T3 --> M3["SentimentTransformer(d_model=16, num_heads=4)<br/>Asserts logits (2, 2), attn (2, 4, 6, 6) & non-null embedding grads"]
    T4 --> M4["CausalSelfAttention(max_len=8)<br/>Perturbs token[4] (+99.0); asserts tokens[0..3] invariant (atol=1e-6)"]
    T5 --> M5A["CachedCausalSelfAttention<br/>Asserts 4-step incremental decode == full forward pass (atol=1e-6)"]
    T5 --> M5B["apply_lora_to_gpt(rank=2, alpha=4.0)<br/>Asserts trainable_params > 0 & base weights frozen"]
```
