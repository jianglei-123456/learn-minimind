"""Lesson 01 lab: watch MiniMind turn a prompt into one token, then into a reply.

Run from the workspace root:
    .venv\\Scripts\\python.exe labs\\lesson01_trace.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trace one MiniMind generation step by step.")
    parser.add_argument("--model", default=str(ROOT / "minimind-3"), help="Path or id of the model directory.")
    parser.add_argument("--prompt", default="用一句话解释什么是大语言模型。", help="User message to send.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature; 0 means greedy.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling threshold.")
    parser.add_argument("--top-k", type=int, default=50, help="Keep only the k most likely next tokens.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda.")
    return parser.parse_args()


def preview(tokens: list[int], tokenizer, head: int = 7, tail: int = 10) -> str:
    pieces = [f"{tid}:{tokenizer.decode([tid])!r}" for tid in tokens]
    if len(pieces) <= head + tail:
        return "  ".join(pieces)
    return "  ".join(pieces[:head]) + "  ...  " + "  ".join(pieces[-tail:])


def filter_top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Keep top-k then the smallest top-p nucleus; return masked logits."""
    scores = logits.clone()
    if top_k > 0:
        k = min(top_k, scores.numel())
        cutoff = torch.topk(scores, k).values[-1]
        scores[scores < cutoff] = float("-inf")
    probs = torch.softmax(scores, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    remove = cumulative > top_p
    # Always keep the most likely token, even when its probability alone exceeds top_p.
    remove[0] = False
    scores[sorted_ids[remove]] = float("-inf")
    return scores


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    print("=" * 72)
    print("1) Load MiniMind (only for reading its tokenizer and weights)")
    print("=" * 72)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
    if device.type == "cuda":
        model = model.half()
    model = model.eval().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {type(model).__name__} | params: {n_params / 1e6:.2f}M | device: {device} | dtype: {next(model.parameters()).dtype}")

    print()
    print("=" * 72)
    print("2) Messages -> chat template -> one long string")
    print("=" * 72)
    messages = [{"role": "user", "content": args.prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, open_thinking=False
    )
    print(prompt_text)

    print("=" * 72)
    print("3) String -> token ids (the only input the neural network sees)")
    print("=" * 72)
    encoded = tokenizer(prompt_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    tokens = input_ids[0].tolist()
    print(f"token count: {len(tokens)}  |  input_ids shape: {tuple(input_ids.shape)}")
    print(preview(tokens, tokenizer))

    print()
    print("=" * 72)
    print("4) One forward pass: token ids -> hidden states -> 6400 logits per position")
    print("=" * 72)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

    logits = outputs.logits
    next_logits = logits[0, -1].float()
    probabilities = torch.softmax(next_logits, dim=-1)
    top_probs, top_ids = torch.topk(probabilities, 5)

    print(f"logits shape: {tuple(logits.shape)}  = (batch, positions, vocab_size)")
    print("We only use the LAST position: logits[0, -1], a vector of 6400 raw scores.")
    print()
    print("Top-5 candidates for the next token (softmax over those 6400 scores):")
    print(f"{'rank':<5}{'token id':<10}{'piece':<18}{'probability':>12}{'raw logit':>12}")
    for rank, (probability, token_id) in enumerate(zip(top_probs.tolist(), top_ids.tolist()), start=1):
        piece = repr(tokenizer.decode([token_id]))
        print(f"{rank:<5}{token_id:<10}{piece:<18}{probability:>11.2%}{next_logits[token_id].item():>12.3f}")

    cache = outputs.past_key_values
    if cache is not None and len(cache) > 0:
        key_shape = tuple(cache[0][0].shape)
        print()
        print(f"KV cache for layer 0: key shape {key_shape} = (batch, kv_heads, positions, head_dim)")
        print("While generating, MiniMind reuses this cache instead of recomputing the whole prefix.")

    print()
    print("=" * 72)
    print("5) Pick one token, append it, and repeat (autoregressive generation)")
    print("=" * 72)
    greedy_id = next_logits.argmax()
    print(f"greedy next token:  {greedy_id.item()} -> {tokenizer.decode([greedy_id.item()])!r}")

    if args.temperature > 0:
        filtered = filter_top_k_top_p(next_logits / args.temperature, args.top_k, args.top_p)
        sample_probs = torch.softmax(filtered, dim=-1)
        sampled_id = torch.multinomial(sample_probs, num_samples=1)
        print(
            f"sampled next token: {sampled_id.item()} -> {tokenizer.decode([sampled_id.item()])!r}"
            f"  (temperature={args.temperature}, top_k={args.top_k}, top_p={args.top_p}, seed={args.seed})"
        )
        print("Sampling can pick a different token than greedy; that is where variety comes from.")

    torch.manual_seed(args.seed)
    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        gen_kwargs.update(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)

    start = time.perf_counter()
    with torch.no_grad():
        generated_ids = model.generate(**gen_kwargs)
    elapsed = time.perf_counter() - start
    new_ids = generated_ids[0, input_ids.shape[1]:]
    reply = tokenizer.decode(new_ids, skip_special_tokens=True)

    print()
    print("-" * 72)
    print(reply.strip())
    print("-" * 72)
    print(f"generated {len(new_ids)} new tokens in {elapsed:.2f}s  ({len(new_ids) / elapsed:.1f} tokens/s)")
    if len(new_ids) >= args.max_new_tokens:
        print("stopped because max_new_tokens was reached")
    else:
        print("stopped because the model emitted the end-of-turn token <|im_end|>")


if __name__ == "__main__":
    main()
