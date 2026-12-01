# Module 5: Production LLM Mechanics (KV-Cache & LoRA)

Two core production optimizations: incremental $O(T)$ autoregressive inference via KV-Caching, and parameter-efficient fine-tuning via frozen-weight Low-Rank Adaptation (`rank=4, alpha=8.0`).

## Architecture & Data Flow

```mermaid
flowchart TD
    subgraph KV_Cache["Incremental KV-Cache Decoding"]
        K1["verify_kv_cache_equivalence()"] --> K2["CachedCausalSelfAttention.forward(x: (B, T_new, d), past_kv)"]
        K2 --> K3["Project q, k, v -> (B, H, T_new, d_k)"]
        K3 --> K4["Concat past_kv along seq dim -> present_kv (B, H, T_total, d_k)"]
        K4 --> K5{"t_new > 1?"}
        K5 -- "Yes (Prefill)" --> K6["Apply triu mask (T_new, T_total)"]
        K5 -- "No (Decode)" --> K7["Attend to all past_kv"]
        K6 & K7 --> K8["Softmax @ V -> W_O -> (out, present_kv)"]
    end

    subgraph LoRA["Low-Rank Adaptation (2.7% Trainable)"]
        L1["apply_lora_to_gpt(model, rank=4, alpha=8.0)"] --> L2["Freeze all base weights (requires_grad=False)"]
        L2 --> L3["Wrap w_q, w_v in LoRALinear"]
        L3 --> L4["forward(x): base_layer(x) + (x @ A @ B) * (alpha/rank)"]
    end
```
