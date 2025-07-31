#!/usr/bin/env python3
"""
Vocabulary-constrained generation using logit masking with beam search.
This approach masks logits to only allow tokens that decode to vocabulary words,
and uses beam search to find high-quality sequences.
"""

import json
import re
from typing import Set, List, Optional, Dict, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList


class VocabularyConstraint:
    """Manages vocabulary constraints for logit masking."""
    
    def __init__(self, vocab_size: Optional[int] = None, data_path: str = "hsk_data.json"):
        self.vocab_size = vocab_size
        self.allowed_words = self._load_vocabulary(data_path, vocab_size)
        self.allowed_decoded_words = self._extract_allowed_characters()
        self.allowed_tokens = None
        
    def _load_vocabulary(self, data_path: str, vocab_size: Optional[int]) -> Set[str]:
        """Load vocabulary from HSK data."""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Sort by frequency
        sorted_data = sorted(data, key=lambda x: x.get('frequency', 0), reverse=True)
        
        if vocab_size:
            sorted_data = sorted_data[:vocab_size]
        
        # Extract words
        words = set()
        for entry in sorted_data:
            word = entry.get('simplified', '')
            if word:
                words.add(word)
        
        return words
    
    def _extract_allowed_characters(self) -> Set[str]:
        """Extract all unique characters from vocabulary."""
        chars = set()
        for word in self.allowed_words:
            chars.update(word)
        # Add punctuation
        chars.update(['。', '，', '！', '？', '、', '：', '；', '"', '"', 
                     ''', ''', '（', '）', '《', '》', '…', '—', ' ', '\n'])
        # add all the original words
        chars.update(self.allowed_words)
        return chars
    
    def build_allowed_tokens(self, tokenizer) -> Set[int]:
        """Build set of allowed token IDs based on tokenizer."""
        allowed_tokens = set()
        print("allowed_decoded_words")
        print(self.allowed_decoded_words)
        
        # Always allow special tokens
        special_ids = [tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id]
        for sid in special_ids:
            if sid is not None:
                allowed_tokens.add(sid)
        
        # Check each token
        for token_id in range(len(tokenizer)):
            try:
                token_text = tokenizer.decode([token_id], skip_special_tokens=False)
                is_allowed = token_text.strip() in self.allowed_decoded_words
                if is_allowed:
                    allowed_tokens.add(token_id)
            except:
                pass
        
        self.allowed_tokens = allowed_tokens
        return allowed_tokens


class VocabularyLogitsProcessor(LogitsProcessor):
    """Logits processor that masks disallowed tokens."""
    
    def __init__(self, allowed_tokens: Set[int], mask_value: float = -1e10):
        self.allowed_tokens = allowed_tokens
        self.allowed_mask = None
        self.mask_value = mask_value
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Create mask if not exists
        if self.allowed_mask is None or self.allowed_mask.shape[0] != scores.shape[1]:
            self.allowed_mask = torch.full((scores.shape[1],), self.mask_value)
            for token_id in self.allowed_tokens:
                self.allowed_mask[token_id] = 0.0
            self.allowed_mask = self.allowed_mask.to(scores.device)
        
        # Apply mask
        scores = scores + self.allowed_mask
        return scores


def generate_with_beam_search(
    model,
    tokenizer,
    prompt: str,
    constraint: VocabularyConstraint,
    num_beams: int = 5,
    max_length: int = 150,
    temperature: float = 0.8,
    device: str = None
) -> Tuple[str, Dict]:
    """Generate story using beam search with vocabulary constraints."""
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Prepare input
    full_prompt = f"写一个关于{prompt}的中文故事：\n\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    
    # Create logits processor
    logits_processor = LogitsProcessorList([
        VocabularyLogitsProcessor(constraint.allowed_tokens)
    ])
    
    # Generate with beam search
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            num_beams=num_beams,
            num_return_sequences=1,
            do_sample=False,  # Beam search is deterministic
            logits_processor=logits_processor,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True
        )
    
    # Decode
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    story = generated_text[len(full_prompt):]
    
    # Get generation info
    info = {
        "num_tokens": len(outputs[0]) - len(inputs.input_ids[0]),
        "beam_size": num_beams
    }
    
    return story, info


def generate_with_diverse_beam_search(
    model,
    tokenizer,
    prompt: str,
    constraint: VocabularyConstraint,
    num_beams: int = 6,
    num_beam_groups: int = 3,
    diversity_penalty: float = 0.5,
    max_length: int = 150,
    temperature: float = 0.8,
    device: str = None
) -> List[Tuple[str, Dict]]:
    """Generate multiple stories using diverse beam search."""
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Prepare input
    full_prompt = f"写一个关于{prompt}的中文故事：\n\n"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    
    # Create logits processor
    logits_processor = LogitsProcessorList([
        VocabularyLogitsProcessor(constraint.allowed_tokens)
    ])
    
    # Generate with diverse beam search
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            num_beams=num_beams,
            num_beam_groups=num_beam_groups,
            diversity_penalty=diversity_penalty,
            num_return_sequences=num_beam_groups,  # Return one per group
            temperature=temperature,
            do_sample=False,
            logits_processor=logits_processor,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            early_stopping=True
        )
    
    # Decode all outputs
    stories = []
    for i, output in enumerate(outputs):
        generated_text = tokenizer.decode(output, skip_special_tokens=True)
        story = generated_text[len(full_prompt):]
        
        info = {
            "sequence_id": i,
            "num_tokens": len(output) - len(inputs.input_ids[0]),
            "beam_group": i
        }
        
        stories.append((story, info))
    
    return stories


def validate_story(story: str, constraint: VocabularyConstraint) -> Tuple[bool, List[str], Dict]:
    """Validate story and provide detailed analysis."""
    remaining = story
    used_words = []
    violations = []
    
    while remaining:
        # Skip non-Chinese characters
        if remaining and not re.match(r'[\u4e00-\u9fff]', remaining[0]):
            remaining = remaining[1:]
            continue
        
        # Try to match a word from vocabulary
        matched = False
        for word in sorted(constraint.allowed_words, key=len, reverse=True):
            if remaining.startswith(word):
                used_words.append(word)
                remaining = remaining[len(word):]
                matched = True
                break
        
        if not matched and remaining and re.match(r'[\u4e00-\u9fff]', remaining[0]):
            violations.append(remaining[0])
            remaining = remaining[1:]
    
    # Analysis
    chinese_chars = [c for c in story if re.match(r'[\u4e00-\u9fff]', c)]
    analysis = {
        "total_chars": len(story),
        "chinese_chars": len(chinese_chars),
        "unique_chinese_chars": len(set(chinese_chars)),
        "words_used": len(used_words),
        "unique_words_used": len(set(used_words)),
        "violations": len(violations),
        "unique_violations": len(set(violations))
    }
    
    return len(violations) == 0, violations, analysis


def main():
    """Test beam search with logit masking."""
    print("Vocabulary-Constrained Generation with Beam Search")
    print("=" * 60)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # Load model
    model_name = "Qwen/Qwen3-30B-A3B"
    print(f"Loading model {model_name}...")
    
    try: 
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True) 
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True
        )
        
        print("✅ Model loaded successfully\n")
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Test cases
    test_cases = [
        ("春天的花园", 100, 3),
        ("月亮上的冒险", 500, 5),
        ("朋友之间的故事", 1000, 5),
        ("神奇的旅行", 3197, 8),  # Full vocabulary with more beams
    ]
    
    for prompt, vocab_size, num_beams in test_cases:
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"Vocabulary: {vocab_size} words, Beams: {num_beams}")
        print('='*60)
        
        # Create constraint
        constraint = VocabularyConstraint(vocab_size)
        print(f"Building allowed tokens...")
        allowed_tokens = constraint.build_allowed_tokens(tokenizer)
        print(f"Allowed tokens: {len(allowed_tokens):,} / {len(tokenizer):,}")
        
        # Method 1: Standard beam search
        print("\n1. Standard Beam Search:")
        try:
            story, info = generate_with_beam_search(
                model, tokenizer, prompt, constraint,
                num_beams=num_beams, max_length=100, device=device
            )
            
            print(f"Generated ({info['num_tokens']} tokens):")
            print(story)
            
            # Validate
            is_valid, violations, analysis = validate_story(story, constraint)
            print(f"\nValidation: {'✅ PASS' if is_valid else '❌ FAIL'}")
            print(f"Analysis: {analysis}")
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
        
        # Method 2: Diverse beam search (if beam size allows)
        if num_beams >= 6:
            print("\n2. Diverse Beam Search (3 groups):")
            try:
                stories = generate_with_diverse_beam_search(
                    model, tokenizer, prompt, constraint,
                    num_beams=6, num_beam_groups=3,
                    diversity_penalty=0.5, max_length=80, device=device
                )
                
                for i, (story, info) in enumerate(stories):
                    print(f"\nVariant {i+1} ({info['num_tokens']} tokens):")
                    print(story)
                    
                    is_valid, _, analysis = validate_story(story, constraint)
                    print(f"Valid: {'✅' if is_valid else '❌'}, Words: {analysis['unique_words_used']}")
                    
            except Exception as e:
                print(f"Error: {e}")
    
    print("\n" + "="*60)
    print("Summary:")
    print("- Logit masking ensures only vocabulary tokens are generated")
    print("- Beam search finds high-quality sequences within constraints")
    print("- Diverse beam search generates multiple story variants")
    print("- All generation respects vocabulary constraints at token level")


if __name__ == "__main__":
    main()