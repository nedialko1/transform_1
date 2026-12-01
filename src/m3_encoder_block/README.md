# Module 3: Transformer Encoder Block

End-to-end trained Transformer Encoder (`d_model=32, num_heads=4`) solving compositional sentiment analysis with negations (`not`) and contrast clauses (`but`).

## Architecture & Data Flow

```mermaid
flowchart TD
    A["train_and_evaluate()"] --> B["build_vocab_and_encode(max_len=8) -> (B, T)"]
    B --> C["SentimentTransformer.forward(input_ids)"]
    
    C --> D["token_emb + pos_emb -> x (B, T, d_model)"]
    D --> E["TransformerEncoderBlock.forward(x)"]
    
    E --> F["MultiHeadSelfAttention(num_heads=4, d_k=8)"]
    F --> G["Split Heads -> (B, H, T, d_k) -> Attn -> W_O"]
    D & G --> H["Residual Add + LayerNorm(norm1)"]
    
    H --> I["FFN: Linear(32->64) -> GELU -> Linear(64->32)"]
    H & I --> J["Residual Add + LayerNorm(norm2)"]
    
    J --> K["Mean Pool(dim=1) -> Linear(32->2) -> logits (B, 2)"]
