#!/usr/bin/env python3
"""
Alternative script using Qwen3-14B which fits comfortably on 16GB GPU.
This provides excellent performance while being memory-efficient.
"""

from vllm import LLM, SamplingParams
import torch

# Use Qwen3-14B instead - fits on 16GB GPU with room to spare
MODEL_NAME = "Qwen/Qwen3-8B"  # or "Qwen/Qwen3-8B" for even more headroom

# Sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=512,
)

# Load the vLLM engine with optimal settings for 16GB GPU
llm = LLM(
    model=MODEL_NAME,
    dtype="auto",  # Will use bfloat16 or float16 automatically
    trust_remote_code=True,
    max_model_len=2048,  # Good context length
    gpu_memory_utilization=0.9,  # Leave some headroom
    enforce_eager=True,
)

# Chat template (Qwen 3 chat format)
def make_prompt(message: str):
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"

# Inference
prompt = make_prompt("Give me a short introduction to large language models.")
outputs = llm.generate(prompt, sampling_params)

# Print results
for output in outputs:
    print("Generated:\n", output.outputs[0].text)

# Print memory usage
if torch.cuda.is_available():
    print(f"\nGPU Memory Used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")