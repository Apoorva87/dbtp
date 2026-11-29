# SPDX-License-Identifier: MIT
"""Shared test workload: a tiny transformer-style block on the GPU with MLX.

The CPU builds MLX's lazy graph and launches Metal kernels; the GPU runs them.
Tools are tested on whether they can see each kernel launch from the CPU side
(name, sizes, the CPU code that launched it) and anything about GPU-side work.
"""
import mlx.core as mx

B, T, D, H = 1, 128, 256, 4  # batch, tokens, model width, heads


def attention(x, wq, wk, wv, wo):
    q, k, v = x @ wq, x @ wk, x @ wv
    hd = D // H
    q = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
    k = k.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
    v = v.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
    scores = (q @ k.transpose(0, 1, 3, 2)) * (hd ** -0.5)
    out = mx.softmax(scores, axis=-1) @ v
    return out.transpose(0, 2, 1, 3).reshape(B, T, D) @ wo


def mlp(x, w1, w2):
    return mx.maximum(x @ w1, 0) @ w2


def main():
    mx.random.seed(0)
    x = mx.random.normal((B, T, D))
    wq, wk, wv, wo = (mx.random.normal((D, D)) * 0.02 for _ in range(4))
    w1 = mx.random.normal((D, 4 * D)) * 0.02
    w2 = mx.random.normal((4 * D, D)) * 0.02
    h = x + attention(x, wq, wk, wv, wo)
    y = h + mlp(h, w1, w2)
    mx.eval(y)
    print(f"device={mx.default_device()} result sum={y.sum().item():.4f}")
    proj = 4 * 2 * B * T * D * D
    attn = 2 * 2 * B * H * T * T * (D // H)
    ffn = 2 * 2 * B * T * D * 4 * D
    print(f"expected matmul FLOPs: qkvo={proj} attn={attn} mlp={ffn} total={proj + attn + ffn}")


if __name__ == "__main__":
    main()
