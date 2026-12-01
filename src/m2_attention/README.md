# Module 2: Scaled Dot-Product Self-Attention

Winograd schema pronoun resolver in PyTorch. Demonstrates how static token vectors dynamically re-weight their representations based on surrounding context.

## Architecture & Data Flow

```mermaid
flowchart TD
    A["run_winograd_experiment()"] --> B["SingleAttentionHead(d_model=4, d_k=2)"]
    B --> C["forward(x: (T, d_model))"]
    
    C --> D["Project Q = x @ W_Q -> (T, d_k)"]
    C --> E["Project K = x @ W_K -> (T, d_k)"]
    C --> F["Project V = x @ W_V -> (T, d_k)"]
    
    D & E & F --> G["scaled_dot_product_attention(q, k, v)"]
    G --> H["Scores = (Q @ K^T) / sqrt(d_k) -> (T, T)"]
    H --> I["Softmax(dim=-1) -> attn_weights (T, T)"]
    I & F --> J["attn_weights @ V -> output (T, d_k)"]
