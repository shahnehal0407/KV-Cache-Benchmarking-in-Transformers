This project explores how Key-Value (KV) caching improves the efficiency of autoregressive decoding in decoder-only Transformers.

We first implement a simple 2-layer Transformer model with support for KV caching, ensuring the outputs with and without caching are identical. To measure the effect, we run benchmarks on generating 20 tokens across different prompt lengths (10, 50, 100) and record the latency. The results are plotted to compare cached versus non-cached runs.

Alongside the implementation, the project also covers the memory analysis of KV cache usage, the maximum batch size fitting in GPU memory, and the arithmetic intensity differences between prefill and decode phases. This provides both a practical and theoretical understanding of how caching speeds up inference in large language models.

Technologies used: Python, NumPy, Matplotlib.
