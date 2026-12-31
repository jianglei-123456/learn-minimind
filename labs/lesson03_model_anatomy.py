"""Lesson 03 lab: walk MiniMind's skeleton and verify the parameter ledger.

Run from the workspace root:
    .venv\\Scripts\\python.exe labs\\lesson03_model_anatomy.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT = "用一句话解释什么是大语言模型。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect MiniMind's shape flow and parameter ledger.")
    parser.add_argument("--model", default=str(ROOT / "minimind-3"), help="Path to the model directory.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Single user message to trace.")
    return parser.parse_args()


def rule(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def fmt(n: int) -> str:
    return f"{n:,}"


def count_ledger(config) -> dict[str, int]:
    """Hand calculation from MiniMindConfig fields (no model needed)."""
    h = config.hidden_size
    v = config.vocab_size
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    d = config.head_dim
    inter = config.intermediate_size

    q = h * (q_heads * d)
    k = h * (kv_heads * d)
    v_proj = h * (kv_heads * d)
    o = (q_heads * d) * h
    attn = q + k + v_proj + o
    qk_norm = 2 * d
    mlp = 3 * h * inter
    block_norms = 2 * h
    per_block = attn + qk_norm + mlp + block_norms
    embed = v * h
    final_norm = h
    total = embed + per_block * config.num_hidden_layers + final_norm
    return {
        "q": q,
        "k": k,
        "v": v_proj,
        "o": o,
        "attn": attn,
        "qk_norm": qk_norm,
        "mlp": mlp,
        "block_norms": block_norms,
        "per_block": per_block,
        "all_blocks": per_block * config.num_hidden_layers,
        "embed": embed,
        "final_norm": final_norm,
        "total": total,
        "untied": total + embed,
    }


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).eval()
    cfg = model.config

    rule("1) Model card: config.json fields + measured parameter count")
    measured_total = sum(p.numel() for p in model.parameters())
    print(f"class: {type(model).__name__}  |  layers type: {type(model.model.layers).__name__} ({len(model.model.layers)})")
    print(
        f"hidden_size={cfg.hidden_size}  num_hidden_layers={cfg.num_hidden_layers}  "
        f"num_attention_heads={cfg.num_attention_heads}  num_key_value_heads={cfg.num_key_value_heads}"
    )
    print(
        f"head_dim={cfg.head_dim}  intermediate_size={cfg.intermediate_size}  vocab_size={cfg.vocab_size}  "
        f"max_position_embeddings={cfg.max_position_embeddings}  tie_word_embeddings={cfg.tie_word_embeddings}"
    )
    print(f"measured parameters: {fmt(measured_total)}  ({measured_total / 1e6:.2f}M)")

    rule("2) Shape flow through one forward pass (hooks on the real model)")
    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, open_thinking=False
    )
    input_ids = tokenizer(text, return_tensors="pt").input_ids
    print(f"prompt tokens: {input_ids.shape[1]}  (single turn, open_thinking=False)")

    shapes: dict[str, tuple[int, ...]] = {}

    def capture(name: str, mod, inputs, output) -> None:
        tensor = output[0] if isinstance(output, tuple) else output
        shapes[name] = tuple(tensor.shape)

    model.model.embed_tokens.register_forward_hook(lambda m, i, o: capture("embed_tokens", m, i, o))
    for idx in (0, 3, len(model.model.layers) - 1):
        model.model.layers[idx].register_forward_hook(
            lambda m, i, o, idx=idx: capture(f"layers.{idx}", m, i, o)
        )
    model.model.norm.register_forward_hook(lambda m, i, o: capture("norm", m, i, o))
    model.lm_head.register_forward_hook(lambda m, i, o: capture("lm_head", m, i, o))

    with torch.no_grad():
        outputs = model(input_ids)

    print(f"{'module':<14} {'output shape':<18} note")
    print(f"{'input_ids':<14} {str(tuple(input_ids.shape)):<18} dtype={input_ids.dtype}, token ids")
    for name in ["embed_tokens", "layers.0", "layers.3", f"layers.{len(model.model.layers) - 1}", "norm"]:
        print(f"{name:<14} {str(shapes[name]):<18} hidden width stays {cfg.hidden_size}")
    print(f"{'lm_head':<14} {str(shapes['lm_head']):<18} last dim becomes vocab_size={cfg.vocab_size}")
    next_id = int(outputs.logits[0, -1].argmax())
    print(f"logits         {str(tuple(outputs.logits.shape)):<16} -> greedy next token: {next_id} ({tokenizer.decode([next_id])!r})")
    print("Structure: input_ids -> embed_tokens -> 8 x Block -> final norm -> lm_head -> logits")

    rule("3) Inside one Block: named parameters and shapes (layers.0)")
    block = model.model.layers[0]
    for name, p in block.named_parameters():
        print(f"  {name:<38} {str(tuple(p.shape)):<16} {fmt(p.numel()):>10}")
    measured_block = sum(p.numel() for p in block.parameters())
    print(f"  {'one block total':<38} {'':<16} {fmt(measured_block):>10}")
    n_layers = len(model.model.layers)
    print(f"  x {n_layers} identical-in-structure blocks -> {fmt(measured_block * n_layers)}")

    rule("4) Parameter ledger: hand calculation vs measured")
    ledger = count_ledger(cfg)
    measured_embed = model.model.embed_tokens.weight.numel()
    measured_norm = model.model.norm.weight.numel()

    h = cfg.hidden_size
    inter = cfg.intermediate_size
    d = cfg.head_dim
    rows = [
        ("embed_tokens (also lm_head)", f"{cfg.vocab_size} x {h}", ledger["embed"], measured_embed),
        ("  attn q_proj", f"{h} x {cfg.num_attention_heads * d}", ledger["q"], block.self_attn.q_proj.weight.numel()),
        ("  attn k_proj + v_proj", f"2 x {h} x {cfg.num_key_value_heads * d}", ledger["k"] + ledger["v"], block.self_attn.k_proj.weight.numel() + block.self_attn.v_proj.weight.numel()),
        ("  attn o_proj", f"{cfg.num_attention_heads * d} x {h}", ledger["o"], block.self_attn.o_proj.weight.numel()),
        ("  attn q_norm + k_norm", f"2 x {d}", ledger["qk_norm"], block.self_attn.q_norm.weight.numel() + block.self_attn.k_norm.weight.numel()),
        ("  mlp gate + up + down", f"3 x {h} x {inter}", ledger["mlp"], block.mlp.gate_proj.weight.numel() + block.mlp.up_proj.weight.numel() + block.mlp.down_proj.weight.numel()),
        ("  block norms (2)", f"2 x {h}", ledger["block_norms"], block.input_layernorm.weight.numel() + block.post_attention_layernorm.weight.numel()),
    ]
    print(f"{'component':<30} {'formula':<20} {'hand':>12} {'measured':>12}  ok")
    for label, formula, hand, measured in rows:
        print(f"{label:<30} {formula:<20} {fmt(hand):>12} {fmt(measured):>12}  {hand == measured}")
    print(f"{'one block':<30} {'sum of rows':<20} {fmt(ledger['per_block']):>12} {fmt(measured_block):>12}  {ledger['per_block'] == measured_block}")
    print(f"{'all blocks (x' + str(n_layers) + ')':<30} {str(n_layers) + ' x block':<20} {fmt(ledger['all_blocks']):>12} {fmt(measured_block * n_layers):>12}  {ledger['all_blocks'] == measured_block * n_layers}")
    print(f"{'final norm':<30} {'hidden_size':<20} {fmt(ledger['final_norm']):>12} {fmt(measured_norm):>12}  {ledger['final_norm'] == measured_norm}")
    print(f"{'lm_head':<30} {'tied to embed':<20} {0:>12} {0:>12}  True")
    print("-" * 80)
    print(f"hand total     = {fmt(ledger['total'])}")
    print(f"measured total = {fmt(measured_total)}")
    print(f"MATCH: {ledger['total'] == measured_total}  ->  {ledger['total'] / 1e6:.2f}M parameters")

    rule("5) Weight tying: embed_tokens and lm_head are one tensor")
    embed_w = model.model.embed_tokens.weight
    head_w = model.lm_head.weight
    same_object = head_w is embed_w
    same_storage = head_w.data_ptr() == embed_w.data_ptr()
    state_dict = model.state_dict()
    state_total = sum(t.numel() for t in state_dict.values())
    print(f"lm_head.weight is embed_tokens.weight: {same_object}  |  same storage: {same_storage}")
    print(f"sum(model.parameters()) = {fmt(measured_total)}  (shared tensor counted once)")
    print(f"sum(state_dict().values()) = {fmt(state_total)}  ({len(state_dict)} keys, both names point to the same numbers)")
    print(f"if untied, the model would have {fmt(ledger['untied'])} parameters")
    weights_path = Path(args.model) / "model.safetensors"
    if weights_path.exists():
        size = weights_path.stat().st_size
        print(
            f"model.safetensors: {fmt(size)} bytes / {fmt(measured_total)} params = "
            f"{size / measured_total:.2f} bytes/param -> two-byte weights (fp16/bf16) + header"
        )
    print(
        f"memory estimate for this model: fp32 = {measured_total * 4 / 1024**2:.1f} MiB, "
        f"fp16/bf16 = {measured_total * 2 / 1024**2:.1f} MiB (weights only)"
    )

    rule("6) What-if: shrink the model and re-check the ledger (native MiniMind code)")
    sys.path.insert(0, str(ROOT / "minimind"))
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    tiny_cfg = MiniMindConfig(hidden_size=256, num_hidden_layers=2)
    tiny = MiniMindForCausalLM(tiny_cfg)
    tiny_measured = sum(p.numel() for p in tiny.parameters())
    tiny_hand = count_ledger(tiny_cfg)["total"]
    print(
        f"config: hidden_size=256  num_hidden_layers=2  head_dim={tiny_cfg.head_dim}  "
        f"intermediate_size={tiny_cfg.intermediate_size}"
    )
    print(f"hand formula = {fmt(tiny_hand)}  measured = {fmt(tiny_measured)}  MATCH: {tiny_hand == tiny_measured}")
    print("Scale rule: per-layer projection params grow like hidden^2; embedding grows like vocab x hidden.")
    print("That is why width (hidden_size) is the expensive knob, and why MiniMind keeps 64M small.")


if __name__ == "__main__":
    main()
