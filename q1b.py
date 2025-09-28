import math

# Set the tensor parallelism dimension (number of GPUs)
X = 4  # For example, using 4 GPUs

# Values obtained from part (a)
param_memory_gb = 12.86  # Total parameter memory in GB
kv_cache_gb     = 0.54   # KV cache per request in GB
GPU_MEMORY_GB   = 80     # Total GPU memory per GPU in GB

# With tensor parallelism, each GPU holds 1/X of the parameters and 1/X of the KV cache per request.
# However, since the memory requirement for a request scales equally, the effective maximum batch size is given by:
# B_max_TP = floor((GPU_MEMORY_GB * X - param_memory_gb) / kv_cache_gb)
#
# Explanation:
# - GPU_MEMORY_GB * X gives the total aggregated memory across all GPUs.
# - Subtracting the parameter memory (which is not parallelized) yields the remaining memory available for KV caches.
# - Dividing this by the KV cache requirement per request tells you how many requests can be processed in parallel.

max_batch_size_tp = math.floor((GPU_MEMORY_GB * X - param_memory_gb) / kv_cache_gb)

print("For tensor parallelism with X =", X, "GPUs, the maximum batch size is:", max_batch_size_tp)
