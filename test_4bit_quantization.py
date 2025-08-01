#!/usr/bin/env python3
"""
Script to run Qwen3-30B with 4-bit quantization using bitsandbytes.
This might allow it to fit on a 16GB GPU.
"""

from vllm import LLM, SamplingParams
import torch
import os

# Set environment variables for memory optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MODEL_NAME = "Qwen/Qwen3-30B-A3B-FP8"

# Conservative sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=256,
)

try:
    print("Attempting to load 30B model with 4-bit quantization...")
    llm = LLM(
        model=MODEL_NAME,
        quantization="bitsandbytes",  # Use 4-bit quantization
        load_format="auto",
        trust_remote_code=True,
        max_model_len=1024,  # Moderate context length
        gpu_memory_utilization=0.95,
        enforce_eager=True,
        dtype="half",  # Use float16
    )
    print("Model loaded successfully with 4-bit quantization!")
    
    # Chat template
    def make_prompt(message: str):
        return f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
    
    # Test inference
    prompt = make_prompt("Explain quantum computing in simple terms.")
    outputs = llm.generate(prompt, sampling_params)
    
    # Print results
    for output in outputs:
        print("Generated:\n", output.outputs[0].text)
    
    # Print memory usage
    if torch.cuda.is_available():
        print(f"\nGPU Memory Used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"GPU Memory Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        
except Exception as e:
    print(f"Failed to load model with 4-bit quantization: {e}")
    print("\nNote: You may need to install bitsandbytes:")
    print("pip install bitsandbytes")