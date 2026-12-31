"""P02 lab: vectors, matrices and linear maps needed to read MiniMind.

Run from the workspace root:
    .venv\\Scripts\\python.exe labs\\p02_vectors_and_matrices.py
"""

from __future__ import annotations

import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn.functional as F


def rule(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    torch.set_printoptions(precision=4, sci_mode=False)

    rule("1) Vectors: dot product, norm, cosine")
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([1.0, 2.0])
    dot = torch.dot(a, b)
    norm_a = a.norm()
    norm_b = b.norm()
    cos = dot / (norm_a * norm_b)
    angle = math.degrees(math.acos(cos.item()))
    print("a:", a.tolist(), "| b:", b.tolist(), "| shape:", tuple(a.shape))
    print("dot = 3*1 + 4*2 =", round(dot.item(), 4), "| a @ b =", round((a @ b).item(), 4))
    print("||a|| = sqrt(3^2+4^2) =", round(norm_a.item(), 4), "| ||b|| =", round(norm_b.item(), 4))
    print("cos(a,b) = dot / (||a||*||b||) =", round(cos.item(), 4), "| angle =", round(angle, 1), "degrees")
    print("unit vector a / ||a||:", [round(v, 4) for v in (a / norm_a).tolist()], "| norm:", round((a / norm_a).norm().item(), 4))
    e1 = torch.tensor([1.0, 0.0])
    e2 = torch.tensor([0.0, 1.0])
    print("orthogonal: [1,0] dot [0,1] =", round(torch.dot(e1, e2).item(), 4), "| cosine =", round((torch.dot(e1, e2) / (e1.norm() * e2.norm())).item(), 4))
    cos_scaled = torch.dot(a, b * 2) / (a.norm() * (b * 2).norm())
    print("scaled b*2: cosine(a, 2b) =", round(cos_scaled.item(), 4), "(direction unchanged, length doubled)")
    print("attention score(q,k) = q dot k: ONE scalar per query-key pair; lm_head score = row dot hidden.")

    rule("2) Matrix multiplication: shape rule + transpose")
    A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])            # (2, 3)
    B = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])         # (3, 2)
    C = A @ B
    manual = torch.tensor([
        [torch.dot(A[0], B[:, 0]), torch.dot(A[0], B[:, 1])],
        [torch.dot(A[1], B[:, 0]), torch.dot(A[1], B[:, 1])],
    ])
    print("A shape:", tuple(A.shape), "| B shape:", tuple(B.shape), "| A @ B shape:", tuple(C.shape))
    print("C = A @ B:", C.tolist())
    print("manual row-dot-column matches:", torch.allclose(C, manual))
    print("C[0,0] = row0(A) dot col0(B) = 1*1 + 2*0 + 3*1 =", round(C[0, 0].item(), 4))
    print("A.T shape:", tuple(A.T.shape), "| B.T shape:", tuple(B.T.shape), "| C.T:", C.T.tolist())
    BA = B @ A
    print("B @ A shape:", tuple(BA.shape), "-> order matters: A@B is (2,2), B@A is (3,3)")
    print("B @ A:", BA.tolist())

    Q = torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]])        # (1, 2, 4)
    K = torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]])  # (1, 3, 4)
    scores = Q @ K.transpose(-2, -1)
    print("Q shape:", tuple(Q.shape), "| K shape:", tuple(K.shape), "| K.transpose(-2,-1) shape:", tuple(K.transpose(-2, -1).shape))
    print("Q @ K^T -> scores shape:", tuple(scores.shape), "(batch=1, 2 queries x 3 keys)")
    print("scores[0]:", [[round(v, 4) for v in row] for row in scores[0].tolist()])
    print("manual scores[0,1,2] = q1 dot k2 = 0*1 + 1*1 + 0*0 + 1*0 =", round(torch.dot(Q[0, 1], K[0, 2]).item(), 4), "| tensor:", round(scores[0, 1, 2].item(), 4))
    print("MiniMind: xq [B,8,T,96] @ xk^T [B,8,96,T] -> scores [B,8,T,T]; the 96 dims are summed away.")

    rule("3) Outer product and rank-1 pieces")
    u = torch.tensor([1.0, 2.0, 3.0])
    v = torch.tensor([4.0, 5.0])
    outer = u.unsqueeze(1) @ v.unsqueeze(0)
    print("u.unsqueeze(1) shape:", tuple(u.unsqueeze(1).shape), "| v.unsqueeze(0) shape:", tuple(v.unsqueeze(0).shape))
    print("outer u v^T shape:", tuple(outer.shape), "| values:", outer.tolist())
    print("matches torch.outer:", torch.allclose(outer, torch.outer(u, v)), "| rank:", torch.linalg.matrix_rank(outer).item())
    pieces = []
    for k in range(A.shape[1]):
        piece = A[:, k].unsqueeze(1) @ B[k].unsqueeze(0)
        pieces.append(piece)
        print(f"k={k}: col{k}(A) {A[:, k].tolist()} outer row{k}(B) {B[k].tolist()} -> {piece.tolist()}")
    print("sum of rank-1 pieces == A @ B:", torch.allclose(sum(pieces), C))
    print("Every piece has rank 1; the inner dimension k=3 is how many rank-1 pieces you add.")

    rule("4) Rank: how many independent directions")
    M1 = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
    M2 = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    M3 = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [1.0, 0.0, 1.0]])
    print("M1 rows are multiples of row0 -> rank:", torch.linalg.matrix_rank(M1).item())
    print("M2 has two independent rows -> rank:", torch.linalg.matrix_rank(M2).item())
    print("M3 has three independent rows -> rank:", torch.linalg.matrix_rank(M3).item())
    print("All three have shape (3, 3); rank counts independent directions, not entries.")
    g = torch.Generator().manual_seed(7)
    Bsmall = torch.randn(6, 2, generator=g)
    Asmall = torch.randn(2, 5, generator=g)
    Wlow = Bsmall @ Asmall
    print("B (6,2) @ A (2,5) -> W shape:", tuple(Wlow.shape), "| rank:", torch.linalg.matrix_rank(Wlow).item(), "(<= 2)")

    rule("5) Low-rank approximation and LoRA parameter budget")
    g2 = torch.Generator().manual_seed(42)
    W = torch.randn(64, 64, generator=g2)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    print("W shape:", tuple(W.shape), "| number of singular values:", S.numel(), "| full params:", W.numel())
    for r in (1, 2, 4, 8):
        Wr = (U[:, :r] * S[:r]) @ Vh[:r, :]
        energy = (S[:r] ** 2).sum() / (S ** 2).sum()
        rel_err = (W - Wr).norm() / W.norm()
        stored = 2 * r * 64
        print(f"rank-{r}: stored as B(64,{r}) + A({r},64) = {stored} params | captured energy = {energy.item():.4f} | relative error = {rel_err.item():.4f}")
    d = 768
    full = d * d
    for r in (8, 16):
        lora = 2 * r * d
        print(f"MiniMind LoRA on 768x768 Linear (q_proj/o_proj), rank={r}: A({r}x{d}) + B({d}x{r}) = {lora} params = {lora / full * 100:.2f}% of {full}")
    g3 = torch.Generator().manual_seed(11)
    W_exact = torch.randn(32, 4, generator=g3) @ torch.randn(4, 32, generator=g3)
    u2, s2, vh2 = torch.linalg.svd(W_exact, full_matrices=False)
    W4 = (u2[:, :4] * s2[:4]) @ vh2[:4, :]
    print("exact rank-4 (32,32) matrix: matrix_rank =", torch.linalg.matrix_rank(W_exact).item(), "| SVD rank-4 reconstructs allclose:", torch.allclose(W_exact, W4, atol=1e-3))

    rule("6) MiniMind shapes: lm_head, attention scores, LoRA delta")
    torch.manual_seed(3)
    hidden = torch.randn(1, 5, 768)
    W_lm = torch.randn(6400, 768)
    logits = hidden @ W_lm.T
    print("lm_head: hidden (1,5,768) @ weight.T (768,6400) -> logits:", tuple(logits.shape))
    print("last position logits:", tuple(logits[:, -1, :].shape), "| equals F.linear:", torch.allclose(logits[0, -1], F.linear(hidden, W_lm)[0, -1]))

    T, H, D = 5, 8, 96
    q = torch.randn(1, H, T, D)
    k = torch.randn(1, H, T, D)
    attn_scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    print("attention: q (1,8,5,96) @ k^T (1,8,96,5) -> scores:", tuple(attn_scores.shape))
    manual_score = (torch.dot(q[0, 0, 0], k[0, 0, 0]) / math.sqrt(D)).item()
    print("scores[0,0,0,0]:", round(attn_scores[0, 0, 0, 0].item(), 4), "| manual q0 dot k0 / sqrt(96):", round(manual_score, 4))

    Wbase = torch.randn(768, 768)
    x = torch.randn(1, 5, 768)
    r = 8
    A = torch.randn(r, 768)      # LoRA A.weight: [rank, in_features]
    B = torch.randn(768, r)      # LoRA B.weight: [out_features, rank]
    delta = B @ A
    scaling = 1.0
    lora_out = F.linear(F.linear(x, A), B) * scaling
    y_base = F.linear(x, Wbase)
    merged = Wbase + scaling * delta
    print("LoRA delta = B (768,8) @ A (8,768) ->", tuple(delta.shape), "| rank:", torch.linalg.matrix_rank(delta).item())
    print("LoRA forward: x (1,5,768) -> A -> (1,5,8) -> B -> (1,5,768)")
    print("base + LoRA output equals merged weight W + scaling * B @ A:", torch.allclose(y_base + lora_out, F.linear(x, merged), atol=1e-3))
    print("W (768,768) is full-rank; B @ A is rank <= 8, so it can only add an 8-direction update.")
    print()
    print("Next in the main line: L03 uses these shapes for the parameter ledger; L04 uses Q @ K^T for attention; L10 uses B @ A for LoRA.")


if __name__ == "__main__":
    main()
