"""Lesson 02 lab: see how MiniMind's tokenizer and chat template work.

Run from the workspace root:
    .venv\\Scripts\\python.exe labs\\lesson02_tokenizer.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect MiniMind's vocabulary and chat template.")
    parser.add_argument("--model", default=str(ROOT / "minimind-3"), help="Path or id of the model directory.")
    return parser.parse_args()


def rule(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_encoding(tokenizer, text: str) -> None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    pieces = [tokenizer.decode([tid]) for tid in ids]
    restored = tokenizer.decode(ids, skip_special_tokens=False)
    print(f"text: {text!r}")
    print(f"  chars={len(text)}  tokens={len(ids)}  round_trip={restored == text}")
    print(f"  ids:    {ids}")
    print(f"  pieces: {pieces}")


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    rule("1) Vocabulary and special tokens")
    print(f"vocab size: {len(tokenizer)}")
    print(f"bos: {tokenizer.bos_token!r} ({tokenizer.bos_token_id})")
    print(f"eos: {tokenizer.eos_token!r} ({tokenizer.eos_token_id})")
    print(f"pad: {tokenizer.pad_token!r} ({tokenizer.pad_token_id})")
    print(f"added/special tokens: {len(tokenizer.added_tokens_encoder)}")
    ids_to_show = [0, 1, 2, 21, 22, 23, 24, 25, 26, 27, 35]
    print("selected ids:", [(i, tokenizer.decode([i])) for i in ids_to_show])
    print("The first 36 ids are reserved/special tokens; the rest are BPE subwords.")

    rule("2) Text -> token ids -> text")
    print("A tokenizer is not 'split by spaces' and not 'one character = one token'.")
    for text in [
        "用一句话解释什么是大语言模型。",
        "北京今天天气怎么样？",
        "unbelievable tokenization",
        "Hello, 世界!",
    ]:
        show_encoding(tokenizer, text)
        print()

    print("Byte-level fallback (why a single emoji can be several tokens):")
    emoji = "😀"
    emoji_ids = tokenizer.encode(emoji, add_special_tokens=False)
    print(f"  {emoji!r} -> ids {emoji_ids}")
    print(f"  decode each token separately: {[tokenizer.decode([tid]) for tid in emoji_ids]}")
    print(f"  decode all tokens together:   {tokenizer.decode(emoji_ids)!r}  (round trip works)")

    rule("3) Chat template: messages -> one formatted string")
    messages = [{"role": "user", "content": "用一句话解释什么是大语言模型。"}]

    for open_thinking in (False, True):
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=open_thinking,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        print(f"--- single turn | open_thinking={open_thinking} | {len(ids)} tokens ---")
        print(prompt)
        print("tail ids:", ids[-10:], "->", [tokenizer.decode([tid]) for tid in ids[-10:]])
        print()

    print("--- multi-turn with system | open_thinking=False ---")
    multi_turn = [
        {"role": "system", "content": "你是一个简洁的助手。"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好！有什么可以帮你？"},
        {"role": "user", "content": "解释一下 token。"},
    ]
    print(tokenizer.apply_chat_template(multi_turn, tokenize=False, add_generation_prompt=True, open_thinking=False))

    print("--- tool calling | tools + tool_calls + tool response ---")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "查询城市天气",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    tool_messages = [
        {"role": "system", "content": "你是一个乐于助人的助手。"},
        {"role": "user", "content": "北京今天天气怎么样？"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "北京"}}],
        },
        {"role": "tool", "content": '{"weather":"晴","temperature":"22°C"}'},
        {"role": "assistant", "content": "北京今天是晴天，22°C。"},
    ]
    print(tokenizer.apply_chat_template(tool_messages, tokenize=False, add_generation_prompt=False, tools=tools))

    rule("4) Why the boundaries matter: assistant-only labels (preview of L09)")
    turn_messages = [
        {"role": "user", "content": "用一句话解释什么是大语言模型。"},
        {"role": "assistant", "content": "大语言模型是能够理解和生成人类语言的人工智能模型。"},
    ]
    turn_text = tokenizer.apply_chat_template(turn_messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer(turn_text, add_special_tokens=False).input_ids
    assistant_start = tokenizer(tokenizer.bos_token + "assistant\n", add_special_tokens=False).input_ids
    turn_end = tokenizer(tokenizer.eos_token + "\n", add_special_tokens=False).input_ids

    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i:i + len(assistant_start)] == assistant_start:
            start = i + len(assistant_start)
            end = start
            while end < len(ids):
                if ids[end:end + len(turn_end)] == turn_end:
                    break
                end += 1
            for j in range(start, min(end + len(turn_end), len(ids))):
                labels[j] = ids[j]
            i = end + len(turn_end) if end < len(ids) else len(ids)
        else:
            i += 1

    masked_text = tokenizer.decode([ids[k] for k in range(len(ids)) if labels[k] == -100])
    trained_text = tokenizer.decode([ids[k] for k in range(len(ids)) if labels[k] != -100])
    trainable = sum(1 for x in labels if x != -100)
    masked = len(labels) - trainable
    print(f"assistant start marker: {assistant_start} -> {tokenizer.decode(assistant_start)!r}")
    print(f"turn end marker:        {turn_end} -> {tokenizer.decode(turn_end)!r}")
    print(f"tokens: {len(ids)} total, {trainable} trainable, {masked} masked (-100)")
    print(f"MASKED  (no loss): {masked_text!r}")
    print(f"TRAINED (loss):    {trained_text!r}")
    print()
    print("Rule: user/system/boundary tokens are masked; tokens from after 'assistant\\n'")
    print("through '<|im_end|>\\n' are trained. SFTDataset builds these labels in generate_labels().")


if __name__ == "__main__":
    main()
