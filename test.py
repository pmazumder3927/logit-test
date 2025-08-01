# run_qwen3_fp8_vllm.py

from vllm import LLM, SamplingParams
import torch

# Make sure you have enough GPU RAM (48GB recommended)
MODEL_NAME = "Qwen/Qwen3-8B"

# Sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=512,
)

# Load the vLLM engine
llm = LLM(
    model=MODEL_NAME,
    dtype="auto",                 # FP8 is handled by the model config
    trust_remote_code=True,       # Required for Qwen
    max_model_len=512,           # or higher if needed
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
