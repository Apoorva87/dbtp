# SPDX-License-Identifier: MIT
"""Deterministic SmolLM2 decode in MLX for the Metal profiler."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    if not args.model.is_dir() or args.tokens < 1:
        parser.error("Provide a local model directory and a positive token count")

    # Keep a transformer step together when the device's command-buffer limits allow it.
    os.environ["MLX_MAX_OPS_PER_BUFFER"] = "2048"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(args.model.resolve()), trust_remote_code=False)
    prompt = [{"role": "user", "content": "Explain in two short sentences why the sky is blue."}]
    prompt_ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    tokens = [int(token) for token, _ in generate_step(mx.array(prompt_ids), model,
              max_tokens=args.tokens, sampler=make_sampler(temp=0.0))]
    if len(tokens) != args.tokens:
        raise RuntimeError(f"Expected {args.tokens} tokens, received {len(tokens)}")
    print(tokenizer.decode(tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
