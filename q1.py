#!/usr/bin/env python3
"""
Assignment 4 - Problem 1: KV Cache, Batch Size, and Arithmetic Intensity Calculations

This script computes:
  (a) Total model parameters (from the LLaMA 3 8B breakdown),
      total parameter memory in GB,
      KV cache per request (using the given formula), and
      the maximum batch size that can fit on an 80 GB GPU.
      
  (b) The maximum batch size when using Tensor Parallelism (TP) with a given dimension X.
  
  (d) Arithmetic intensity (FLOPs/byte) for prefill and decode attention functions,
      and plots them in a single figure with two subplots (stacked vertically).
      - The first subplot shows Prefill AI vs. Context Length.
      - The second subplot shows Decode AI vs. Batch Size.
      
All formulas come from our manual derivation.
"""

import math
import numpy as np
import matplotlib.pyplot as plt

# Inputs from the Question

L = 32                  # Number of layers
h1 = 4096               # Embedding dimension (d_model)
h2 = 14336              # FFN inner dimension
V = 128256              # Vocabulary size
s = 1024                # Context length (seqlen)
weight_bytes = 2        # 16-bit precision (in bytes)
kv_cache_bytes = 2      # KV cache element size (in bytes)
GPU_memory_GB = 80      # GPU memory in GB

# Total Model Parameters (from Transformer logic)

attn_params = 4 * (h1 ** 2)            # Query, Key, Value, Output projections
ffn_params = 2 * h1 * h2               # FFN: intermediate and output projections
params_per_layer = attn_params + ffn_params
total_layer_params = L * params_per_layer
embedding_params = V * h1              # Embedding layer only (assuming output shares weights or ignored)

total_params = total_layer_params + embedding_params
total_param_memory_bytes = total_params * weight_bytes
total_param_memory_GB = total_param_memory_bytes / (1024**3)


# KV Cache Calculation using your formula:
# 2 * precision * N_layers * d_model * seqlen * batch
# We'll first compute for batch=1

kv_cache_bytes_per_request = 2 * kv_cache_bytes * L * h1 * s
kv_cache_GB_per_request = kv_cache_bytes_per_request / (1024**3)

# Available GPU memory for KV cache

available_memory_GB = GPU_memory_GB - total_param_memory_GB

# Max batch size = floor(available / kv_per_request)

max_batch_size = math.floor(available_memory_GB / kv_cache_GB_per_request)


# Output Results - Part (a)

print("----- Part 1(a): Single GPU -----")
print(f"Total model parameters: {total_params / 1e9:.4f} Billion")
print(f"Total parameter memory: {total_param_memory_GB:.4f} GB")
print(f"KV cache per request: {kv_cache_GB_per_request:.4f} GB")
print(f"Max batch size possible: {max_batch_size}")

# Part (b): Tensor Parallelism (TP)

def compute_max_batch_with_tp(X):
    #Calculate maximum batch size with tensor parallelism
    model_mem_per_gpu = total_param_memory_GB / X
    kv_cache_per_gpu = kv_cache_GB_per_request / X
    available_gpu_mem = GPU_memory_GB - model_mem_per_gpu
    return math.floor(available_gpu_mem / kv_cache_per_gpu)

X = 2
tp_batch_size = compute_max_batch_with_tp(X)

print("\n----- Part 1(b): With Tensor Parallelism -----")
print(f"TP Dimension (X): {X}")
print(f"Model memory per GPU: {total_param_memory_GB / X:.4f} GB")
print(f"KV cache per request per GPU: {kv_cache_GB_per_request / X:.4f} GB")
print(f"Max batch size per GPU: {tp_batch_size}")

# Part (d): Arithmetic Intensity Calculations and Combined Plot

def flops_prefill(d, N):
    #Calculate FLOPs for prefill phase
    return 4 * d * (N ** 2)

def mem_prefill(d, N, bpe):
    #Calculate memory for prefill phase
    return (4 * (N ** 2) + 4 * N * d) * bpe

def flops_decode(d, N, batch):
    #Calculate FLOPs for decode phase
    return batch * 4 * d * N

def mem_decode(d, N, batch, bpe):
    #Calculate memory for decode phase
    return batch * (2 * d + 2 * N * d + 2 * N) * bpe

def part_d_plots():
    #Generate arithmetic intensity plots
    d = 128
    bpe = 2

    # Compute arithmetic intensity for Prefill (batch=1) as N varies
    N_values = np.array([16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    ai_prefill = []
    for N in N_values:
        flops = flops_prefill(d, N)
        mem_bytes = mem_prefill(d, N, bpe)
        ai_val = flops / mem_bytes if mem_bytes > 0 else 0
        ai_prefill.append(ai_val)

    # Compute arithmetic intensity for Decode (batch=1) as N varies
    ai_decode = []
    for N in N_values:
        flops = flops_decode(d, N, 1)
        mem_bytes = mem_decode(d, N, 1, bpe)
        ai_val = flops / mem_bytes if mem_bytes > 0 else 0
        ai_decode.append(ai_val)

    # Print reference numerical values at N=1024, d=128, batch=1
    flops_pref_1024 = flops_prefill(d, 1024)
    mem_pref_1024 = mem_prefill(d, 1024, bpe)
    ai_pref_1024 = flops_pref_1024 / mem_pref_1024

    flops_dec_1024 = flops_decode(d, 1024, 1)
    mem_dec_1024 = mem_decode(d, 1024, 1, bpe)
    ai_dec_1024 = flops_dec_1024 / mem_dec_1024

    print("\n----- Part 1(d) Results -----")
    print("Prefill AI (N=1024, d=128): {:.2f} FLOPs/byte".format(ai_pref_1024))
    print("Decode AI (N=1024, d=128, batch=1): {:.2f} FLOPs/byte".format(ai_dec_1024))

    # Combined plot: both lines on one graph for easier comparison
 
    plt.figure(figsize=(8,6))
    plt.plot(N_values, ai_prefill, marker='o', label='Prefill AI')
    plt.plot(N_values, ai_decode, marker='o', label='Decode AI')
    
    plt.xscale('log')  # Use log scale on x-axis for context length
    plt.xlabel('Context Length (N)')
    plt.ylabel('Arithmetic Intensity (FLOPs/byte)')
    plt.title('Arithmetic Intensity vs. Context Length (d=128, BPE=2)')
    plt.ylim(0,80)  # Setting y-axis limit for clarity
    plt.legend()
    plt.grid(False)
    plt.show()

def main():
    #Main function to run all calculations
    # ----- Part (d): Arithmetic Intensity Calculations and Combined Plot -----
    print("\n----- Part 1(d) Results -----")
    part_d_plots()

if __name__ == "__main__":
    main()