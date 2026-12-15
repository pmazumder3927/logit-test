# logit-test

Vocabulary-constrained chinese text generation via logit masking and beam search. Scratchpad for [constrained-chinese](https://github.com/pmazumder3927/constrained-chinese).

The idea: take a word list, allow only the tokens whose decoded text is exactly one of its words or characters, and set every other logit to `-1e10` with a `LogitsProcessor`. It works in the sense that the output stays in vocab. From `logitbeam.ipynb` (Qwen3-0.6B, a 14-word list, 3 beams):

```
Masking 151,605 disallowed tokens
Allowing 64 tokens
...
'小明是小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明'
```

Part of the problem is that the tokenizer splits real text into multi-character tokens (`小明是我的好朋友` becomes `小` / `明` / `是我的` / `好朋友`), and exact matching throws those away.

## running it

No dependency list (`pyproject.toml` is the empty `uv init` one). You need `torch` and `transformers`.

- `logitbeam.ipynb`: the step-by-step version on Qwen3-0.6B, with output saved.
- `python logit_mask_beam_search.py`: the same as a script with plain and diverse beam search, on vocab sizes of 100 / 500 / 1000 / 3197 words. Loads Qwen/Qwen3-30B-A3B, so it needs a big GPU.

`hsk_data.json` is the 3,197-word HSK list. The `test*.py` files are unrelated attempts at loading Qwen3 models in vllm.
