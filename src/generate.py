"""
Generate country lyrics from a trained CountryLyricsTransformer checkpoint.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CountryLyricsTransformer, ModelConfig
from model import CountryLyricsTransformer, ModelConfig
from train import TrainConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CHECKPOINT = DATA_DIR / "checkpoints" / "ckpt_step_5000.pt"
DEFAULT_PROMPT = "[verse 1]\n"
DEFAULT_LENGTH = 500
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 0


def load_model(checkpoint_path, device):
    if not checkpoint_path.exists():
        print(f"Error: checkpoint not found: {checkpoint_path}", file=sys.stderr)
        sys.exit(1)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ckpt["model_config"]
    model = CountryLyricsTransformer(model_config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from {checkpoint_path.name}")
    print(f"  Step: {ckpt.get('step', '?')}")
    print(f"  Parameters: {model.num_params():,}")
    print(f"  Config: embed_dim={model_config.embed_dim}, num_blocks={model_config.num_blocks}")
    return model


def load_vocab(vocab_path):
    if not vocab_path.exists():
        print(f"Error: vocab not found: {vocab_path}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(vocab_path.read_text())
    return {
        "char_to_id": data["char_to_id"],
        "id_to_char": {int(k): v for k, v in data["id_to_char"].items()},
    }


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    recent_tokens: torch.Tensor = None,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """
    Sample the next token from logits using temperature, top-k, top-p, and
    optional repetition penalty.

    recent_tokens: shape (1, T_recent) — tokens to penalize for repetition
    repetition_penalty: > 1 discourages repetition; 1.0 disables
    """
    # Step 0: Apply repetition penalty to tokens that appeared recently.
    # Done before temperature so the penalty applies to the raw logits.
    if repetition_penalty > 1.0 and recent_tokens is not None and recent_tokens.numel() > 0:
        unique_ids = torch.unique(recent_tokens)
        for token_id in unique_ids.tolist():
            logit_val = logits[0, token_id]
            if logit_val > 0:
                logits[0, token_id] = logit_val / repetition_penalty
            else:
                logits[0, token_id] = logit_val * repetition_penalty

    # Step 1: Apply temperature
    logits = logits / temperature

    # Step 2: Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = torch.where(logits < kth_value, torch.full_like(logits, float("-inf")), logits)

    # Step 3: Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_indices, sorted_mask)
        logits = logits.masked_fill(mask, float("-inf"))

    # Step 4: Sample
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token


@torch.no_grad()
def generate(
    model: CountryLyricsTransformer,
    vocab: dict,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    repetition_penalty: float = 1.0,
    repetition_window: int = 64,
) -> str:
    """Autoregressively generate text from the model."""
    char_to_id = vocab["char_to_id"]
    id_to_char = vocab["id_to_char"]
    max_context = model.config.max_seq_len

    ids = [char_to_id[c] for c in prompt if c in char_to_id]
    if not ids:
        ids = [char_to_id.get("\n", 0)]

    tokens = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        context = tokens[:, -max_context:]
        logits = model(context)[:, -1, :]

        # Get the recent window of tokens for repetition penalty
        recent = tokens[:, -repetition_window:] if repetition_penalty > 1.0 else None

        next_id = sample_next_token(
            logits, temperature, top_k, top_p,
            recent_tokens=recent,
            repetition_penalty=repetition_penalty,
        )
        tokens = torch.cat([tokens, next_id], dim=1)

    return "".join(id_to_char[i] for i in tokens[0].tolist())


def main():
    parser = argparse.ArgumentParser(
        description="Generate country lyrics from a trained model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--length", type=int, default=DEFAULT_LENGTH)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=1.15,
        help="Penalty for recently-used tokens (1.0 = disabled, 1.1-1.3 typical)")
    parser.add_argument("--repetition_window", type=int, default=64,
        help="How many recent tokens to consider for repetition penalty")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        print(f"Random seed: {args.seed}")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    model = load_model(args.checkpoint, device)
    vocab = load_vocab(DATA_DIR / "vocab.json")

    print("\nGeneration settings:")
    print(f"  Prompt: {args.prompt!r}")
    print(f"  Length: {args.length} tokens")
    print(f"  Temperature: {args.temperature}")
    print(f"  Top-k: {args.top_k if args.top_k > 0 else 'disabled'}")
    print(f"  Top-p: {args.top_p if args.top_p < 1.0 else 'disabled'}")
    print(f"  Repetition penalty: {args.repetition_penalty} (window: {args.repetition_window})")

    print("\n" + "=" * 60)
    output = generate(
        model, vocab,
        prompt=args.prompt,
        max_new_tokens=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
    )
    print(output)
    print("=" * 60)


if __name__ == "__main__":
    main()