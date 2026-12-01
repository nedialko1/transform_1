# Module 4: Autoregressive Decoder-Only GPT

Pre-LayerNorm causal GPT (`num_layers=2, num_heads=4, d_model=32`) trained via shifted next-token prediction to generate valid SQL queries from natural-language prompts.

## Architecture & Data Flow

```mermaid
flowchart TD
    A["main()"] --> B["Training: MiniSQLGPT.forward(x_train: (B, T))"]
    B --> C["token_emb + pos_emb -> (B, T, d_model)"]
    C --> D["GPTBlock x 2 (Pre-LN)"]
    
    subgraph GPTBlock
        D1["norm1(x) -> CausalSelfAttention(causal_mask)"]
        D1 --> D2["scores.masked_fill(upper_tri, -inf)"]
        D2 --> D3["x + Attn -> norm2 -> FFN -> x + FFN"]
    end
    
    D --> E["norm_f -> lm_head -> logits (B, T, vocab_size)"]
    
    A --> F["Inference: generate(idx, max_new_tokens, temperature=0.1)"]
    F --> G["Crop to max_len -> forward() -> logits[:, -1, :]"]
    G --> H["Scale by 1/temp -> Softmax -> multinomial() -> cat(idx)"]
    H -- "Loop until <EOS>" --> F
