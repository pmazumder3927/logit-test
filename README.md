# logit-test

masking an llm's logits down to a chinese word list, the naive way. it stays in vocab. it also only says 小明.

```
   Masking 151,605 disallowed tokens
   Allowing 64 tokens
...
Testing generation with prompt: '小明'
...
'小明是小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明，小明'
...
✅ All characters are in allowed set!
```

(lines from the saved output in `logitbeam.ipynb`: Qwen3-0.6B, a 14-word vocabulary, 3 beams.)

- **allow-list by exact match.** take a word list, collect its words and characters, and allow only the tokens whose decoded text is exactly one of them. everything else gets `-1e10` from a `LogitsProcessor`.
- **beam search under the mask.** `logit_mask_beam_search.py` runs plain and diverse beam search with the mask on, then checks the story by longest-match against the word list.
- **shows why this version isn't enough.** the same notebook prints qwen tokenising `小明是我的好朋友` as `小` / `明` / `是我的` / `好朋友`. real text comes in multi-character tokens that an exact-match list throws away; with the 14-word list, 64 tokens survive.

the grown-up version is [constrained-chinese](https://github.com/pmazumder3927/constrained-chinese): same hsk list, same week, but it masks by allowed characters and validates per word. this repo is the scratchpad.

## running it

there's no dependency list here (`pyproject.toml` is the empty `uv init` one). the code imports `torch` and `transformers`; the `test*.py` files import `vllm`.

```bash
python logit_mask_beam_search.py     # run from the repo root; loads Qwen/Qwen3-30B-A3B, so bring a gpu
```

for the small version, open `logitbeam.ipynb`: it uses Qwen/Qwen3-0.6B and its output is already saved in the file.

## what's here

- `logitbeam.ipynb` — step-by-step: build the allowed set, look at the tokenizer, mask, generate. the later beam-comparison cells have no saved output.
- `logit_mask_beam_search.py` — the same idea as a script, over vocab sizes of 100 / 500 / 1000 / 3197 words.
- `hsk_data.json` — 3,197 hsk entries with frequency, pinyin and meanings. identical to `data/hsk-4.json` in constrained-chinese.
- `test.py`, `test_smaller_model.py`, `test_optimized.py`, `test_4bit_quantization.py` — unrelated-ish: attempts at loading various Qwen3 sizes in vllm, mostly on a 16 GB gpu.
- `main.py` — the `uv init` hello world.
