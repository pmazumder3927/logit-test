#!/usr/bin/env python3
"""
Optimized script to run Qwen3-30B-A3B-FP8 on limited GPU memory.
This uses aggressive memory optimization techniques.
"""

from vllm import LLM, SamplingParams
import torch
import os

# Set environment variables for memory optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use only GPU 0

MODEL_NAME = "Qwen/Qwen3-30B-A3B-FP8"

# Very conservative sampling parameters to save memory
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=128,  # Reduced from 512
)

try:
    # Attempt 1: Most aggressive memory optimization
    print("Attempting to load model with maximum memory optimization...")
    llm = LLM(
        model=MODEL_NAME,
        dtype="auto",
        trust_remote_code=True,
        max_model_len=512,  # Very short context
        enforce_eager=True,  # Disable CUDA graphs to save memory
        max_num_seqs=1,  # Process only one sequence at a time
        quantization="fp8",  # Ensure FP8 quantization is used
        enable_prefix_caching=False,  # Disable to save memory
    )
    print("Model loaded successfully!")
    
except torch.cuda.OutOfMemoryError:
    print("First attempt failed. Trying with even more aggressive settings...")
    
    try:
        # Attempt 2: Ultra-aggressive settings
        llm = LLM(
            model=MODEL_NAME,
            dtype="auto",
            trust_remote_code=True,
            max_model_len=128,  # Extremely short context
            enforce_eager=True,
            max_num_seqs=1, 
            quantization="fp8",
            enable_prefix_caching=False,
            enable_chunked_prefill=False,  # Disable chunked prefill
        )
        print("Model loaded with ultra-aggressive optimization!")
        
    except Exception as e:
        print(f"Unable to load 30B model on 16GB GPU. Error: {e}")
        print("\nRecommendations:")
        print("1. Use a smaller model like Qwen3-14B or Qwen3-8B")
        print("2. Upgrade to a 24GB GPU (RTX 3090/4090)")
        print("3. Use multiple GPUs with tensor parallelism")
        exit(1)

# Chat template (Qwen 3 chat format)
def make_prompt(message: str):
    return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"

# Test with a simple prompt
prompt = make_prompt("What is 2+2?")  # Simple prompt to test
outputs = llm.generate(prompt, sampling_params)

# Print results
for output in outputs:
    print("Generated:\n", output.outputs[0].text)

# Print memory usage
if torch.cuda.is_available():
    print(f"\nGPU Memory Used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")