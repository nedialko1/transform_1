# transform_1: Transformer Architectures From Scratch

A hands-on, first-principles implementation of Transformer architectures in NumPy and PyTorch, progressing from static vector embeddings to a KV-cached, LoRA-adaptable autoregressive GPT.

## Modules

1. **`src/m1_embeddings/semantic_router.py`** — Tokenization, vector spaces, sinusoidal positional encoding, and cosine-similarity support ticket routing.
2. **`src/m2_attention/pronoun_resolver.py`** — Scaled dot-product self-attention resolving Winograd schema pronoun ambiguity.
3. **`src/m3_encoder_block/sentiment_classifier.py`** — Batched Multi-Head Self-Attention, residual connections, LayerNorm, and FFN trained on compositional negation & contrast sentiment classification.
4. **`src/m4_decoder_gpt/mini_sql_gpt.py`** — Pre-LN causal decoder-only Transformer trained on next-token prediction to generate SQL queries with temperature sampling.
5. **`src/m5_production_llm/kv_cache_and_lora.py`** — Incremental $O(T)$ KV-cache decoding and Low-Rank Adaptation (LoRA) parameter-efficient fine-tuning.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```
