"""P01 lab: the smallest PyTorch tour needed to read MiniMind.

Run from the workspace root:
    .venv\\Scripts\\python.exe labs\\p01_pytorch_tour.py
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
import torch.nn.functional as F


def rule(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    torch.manual_seed(42)
    torch.set_printoptions(precision=4, sci_mode=False)

    rule("1) Tensor: values + shape + dtype + device")
    input_ids = torch.tensor([[1, 832, 311, 234, 565]], dtype=torch.long)
    print("input_ids:", input_ids.tolist())
    print("shape:", tuple(input_ids.shape), "| dtype:", input_ids.dtype, "| device:", input_ids.device)
    print("input_ids[0, 0]:", input_ids[0, 0].item())
    print("input_ids[:, 1:3]:", input_ids[:, 1:3].tolist(), "shape:", tuple(input_ids[:, 1:3].shape))
    print("A tensor has a shape; 'batch size 1, 5 token positions' is exactly the shape (1, 5).")

    rule("2) Embedding: a learned lookup table (token id -> vector)")
    embedding = nn.Embedding(6400, 768)
    hidden = embedding(input_ids)
    print("embedding.weight shape:", tuple(embedding.weight.shape), "| params:", embedding.weight.numel())
    print("embedding(input_ids):", tuple(input_ids.shape), "->", tuple(hidden.shape))
    print("id 565 vector (first 4 dims):", [round(v, 4) for v in hidden[0, 4, :4].detach().tolist()])
    print("The id 565 itself is never treated as a number to multiply; it only selects row 565.")

    rule("3) Linear: y = x @ W.T + b (and MiniMind's lm_head shape)")
    hand = nn.Linear(3, 2)
    with torch.no_grad():
        hand.weight.copy_(torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.2, -0.5]]))
        hand.bias.copy_(torch.tensor([0.1, -0.3]))
    x3 = torch.tensor([[2.0, 5.0, 1.0]])
    print("hand example: x [2,5,1] -> Linear(3,2) ->", [[round(v, 4) for v in row] for row in hand(x3).tolist()])
    print("manual: y1 = 0.5*2 + (-1.0)*5 + 2.0*1 + 0.1 = -1.9")
    print("        y2 = 1.0*2 + 0.2*5 + (-0.5)*1 + (-0.3) = 2.2")
    print("weight shape [out=2, in=3]:", tuple(hand.weight.shape), "| bias shape:", tuple(hand.bias.shape))

    linear = nn.Linear(4, 3)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    y = linear(x)
    manual = x @ linear.weight.T + linear.bias
    print("linear.weight shape [out_features, in_features]:", tuple(linear.weight.shape))
    print("linear.bias shape:", tuple(linear.bias.shape))
    print("x [1,4] -> linear -> y [1,3]:", tuple(y.shape), "| matches x @ W.T + b:", torch.allclose(y, manual))

    lm_head = nn.Linear(768, 6400, bias=False)
    fake_hidden = torch.randn(1, 27, 768)
    logits = lm_head(fake_hidden)
    print("MiniMind lm_head weight shape:", tuple(lm_head.weight.shape), "| params:", lm_head.weight.numel())
    print("hidden [1,27,768] -> lm_head -> logits:", tuple(logits.shape))
    print("The last dimension 6400 is the vocabulary size: one score per candidate token.")

    rule("4) Softmax and cross-entropy: scores -> probabilities -> loss")
    toy_logits = torch.tensor([[2.0, 1.0, 0.0]])
    probs = F.softmax(toy_logits, dim=-1)
    print("logits [2,1,0] -> softmax:", [[round(v, 4) for v in row] for row in probs.tolist()], "| sum:", round(probs.sum().item(), 4))

    target = torch.tensor([0])
    ce = F.cross_entropy(toy_logits, target)
    manual_ce = -F.log_softmax(toy_logits, dim=-1)[0, 0]
    print("target is id 0: cross_entropy =", round(ce.item(), 4), "| manual -log p[0] =", round(manual_ce.item(), 4))

    masked_logits = torch.tensor([[1.0, 2.0, 0.5], [0.1, 0.2, 0.7]])
    masked_targets = torch.tensor([-100, 2])
    masked_loss = F.cross_entropy(masked_logits, masked_targets, ignore_index=-100)
    only_second_loss = F.cross_entropy(masked_logits[1:2], masked_targets[1:2])
    print("targets [-100, 2]: loss =", round(masked_loss.item(), 4), "| equals using only row 1:", torch.allclose(masked_loss, only_second_loss))
    print("-100 means 'do not train this position' (that is how SFT masks user tokens).")

    rule("5) Autograd: forward -> loss -> backward -> optimizer step")
    torch.manual_seed(7)
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    labels = torch.tensor([0, 1, 2, 2])
    model = nn.Linear(2, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    logits = model(features)
    loss = F.cross_entropy(logits, labels)
    optimizer.zero_grad()
    loss.backward()
    print("model.weight.requires_grad:", model.weight.requires_grad, "| loss.requires_grad:", loss.requires_grad)
    print("loss.grad_fn:", type(loss.grad_fn).__name__)
    print("model.weight.grad shape:", tuple(model.weight.grad.shape), "| grad norm:", round(model.weight.grad.norm().item(), 4))

    trace = []
    for step in range(201):
        step_logits = model(features)
        step_loss = F.cross_entropy(step_logits, labels)
        optimizer.zero_grad()
        step_loss.backward()
        optimizer.step()
        if step in (0, 10, 50, 100, 200):
            trace.append((step, round(step_loss.item(), 4)))
    print("loss trace (step, loss):", trace)

    with torch.no_grad():
        inference_logits = model(features)
    print("inside torch.no_grad(): output.requires_grad =", inference_logits.requires_grad)
    model.train()
    print("model.train() -> model.training =", model.training)
    model.eval()
    print("model.eval()  -> model.training =", model.training)
    print("backward() fills .grad; optimizer.step() changes weights; zero_grad() clears old gradients.")

    rule("6) Put MiniMind's shapes together (random weights, no real model needed)")
    torch.manual_seed(0)
    token_ids = torch.tensor([[1, 832, 311, 234, 25]], dtype=torch.long)
    embedding = nn.Embedding(6400, 768)
    lm_head = nn.Linear(768, 6400, bias=False)
    hidden = embedding(token_ids)
    all_logits = lm_head(hidden)
    next_token_probs = F.softmax(all_logits[:, -1, :], dim=-1)
    print("token_ids [1,5] -> embedding", tuple(hidden.shape), "-> lm_head", tuple(all_logits.shape))
    print("last position logits [1,6400] -> softmax probs:", tuple(next_token_probs.shape), "| sum:", round(next_token_probs.sum().item(), 4))
    print("argmax next token id (untrained/random):", next_token_probs.argmax(dim=-1).item())
    print("parameters: embedding", embedding.weight.numel(), "+ lm_head", lm_head.weight.numel(), "=", embedding.weight.numel() + lm_head.weight.numel())
    print("In MiniMind, embed_tokens and lm_head share one matrix, so those 4.915M parameters are counted once.")
    print()
    print("Next in the main line: L03 opens the 8 MiniMindBlock layers inside hidden [1,5,768].")


if __name__ == "__main__":
    main()
