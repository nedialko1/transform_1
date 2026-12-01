# Module 1: Tokens, Embeddings & Positional Encoding

Semantic support-ticket router built in pure NumPy. Maps messy text into a dense vector space, injects word-order signals via sinusoidal waves, and routes tickets via cosine similarity.

## Architecture & Data Flow

```mermaid
flowchart TD
    A["main()"] --> B["MiniEmbedder.__init__(vocab, d_model=16)"]
    B --> C["_inject_toy_semantics()"]
    
    A --> D["encode_sentence(text)"]
    D --> E["tokenize(text) -> list[int]"]
    E --> F["embedding_table[ids] -> (T, d_model)"]
    D --> G["get_positional_encoding(seq_len=T) -> (T, d_model)"]
    
    F & G --> H["Elementwise Add + Mean Pool -> (d_model,)"]
    H --> I["cosine_similarity(ticket_vec, category_vec) -> float"]
