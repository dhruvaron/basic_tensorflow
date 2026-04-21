"""
Train the CountryLyricsTransformer on the tokenized corpus.

Usage:
    python src/train.py                    # start fresh
    python src/train.py --resume latest    # resume from latest checkpoint
"""

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import CountryLyricsTransformer, ModelConfig


# ───────── Paths ─────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"
LOG_FILE = PROJECT_ROOT / "data" / "training_log.txt"


# ───────── Training configuration ─────────

@dataclass
class TrainConfig:
    """Hyperparameters that control training."""
    # Data
    batch_size: int = 48            # was 64
    context_length: int = 256       # was 128

    # Optimization
    num_steps: int = 25000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 1000        # was 500
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Evaluation and logging
    eval_interval: int = 500
    eval_batches: int = 50
    sample_interval: int = 1000
    sample_length: int = 400        # was 300 — longer samples to show off bigger model
    sample_temperature: float = 0.8
    checkpoint_interval: int = 2500
    log_interval: int = 50

# ───────── Data loading ─────────

def load_tokens(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load the pre-tokenized corpus from disk, return as CPU tensors + vocab."""
    train_np = np.load(data_dir / "train.npy")
    val_np = np.load(data_dir / "val.npy")
    test_np = np.load(data_dir / "test.npy")

    vocab_data = json.loads((data_dir / "vocab.json").read_text())
    # JSON keys are always strings; convert id_to_char keys back to ints
    vocab = {
        "char_to_id": vocab_data["char_to_id"],
        "id_to_char": {int(k): v for k, v in vocab_data["id_to_char"].items()},
    }

    # Convert to PyTorch tensors. Use long (int64) because that's what Embedding expects.
    # We stay on CPU here; batches get moved to GPU inside get_batch().
    train = torch.from_numpy(train_np.astype(np.int64))
    val = torch.from_numpy(val_np.astype(np.int64))
    test = torch.from_numpy(test_np.astype(np.int64))

    return train, val, test, vocab


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sample a random batch of training examples from the token array.

    Returns:
        X: shape (batch_size, context_length) — input sequences
        Y: shape (batch_size, context_length) — target sequences (X shifted by 1)
    """
    # Valid start positions: 0 through len(tokens) - context_length - 1
    # (need context_length + 1 tokens to produce input + shifted target)
    max_start = len(tokens) - context_length - 1

    # Random start positions for each example in the batch
    starts = torch.randint(0, max_start, (batch_size,))

    # Slice out each window. Stack into (batch_size, context_length + 1).
    windows = torch.stack([tokens[s : s + context_length + 1] for s in starts])

    # Split into input and target
    X = windows[:, :-1]  # everything except the last token
    Y = windows[:, 1:]   # everything except the first token (shifted by 1)

    # Move to target device. pin_memory=True and non_blocking=True would
    # help on CUDA; on MPS we keep it simple.
    X = X.to(device)
    Y = Y.to(device)
    return X, Y

# ───────── Learning rate schedule ─────────

def get_learning_rate(step: int, config: TrainConfig) -> float:
    """
    Linear warmup followed by cosine decay to a minimum LR.

    Shape:
      step 0            → 0
      step warmup_steps → peak learning_rate
      step num_steps    → min_learning_rate
    """
    # Phase 1: linear warmup
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    # Phase 2: cosine decay
    # Progress from 0.0 (just after warmup) to 1.0 (end of training)
    progress = (step - config.warmup_steps) / (config.num_steps - config.warmup_steps)
    progress = min(progress, 1.0)  # clamp in case we train past num_steps

    # Cosine annealing: cos goes from 1 at progress=0 to -1 at progress=1
    # We want a multiplier going from 1 at progress=0 to 0 at progress=1, so:
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + coeff * (config.learning_rate - config.min_learning_rate)

# ───────── Evaluation ─────────

@torch.no_grad()
def estimate_loss(
    model: CountryLyricsTransformer,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    config: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """
    Average the loss over several random batches from each split.
    Gives a less-noisy estimate than single-batch loss.
    """
    model.eval()
    losses = {}

    for split_name, tokens in [("train", train_tokens), ("val", val_tokens)]:
        batch_losses = torch.zeros(config.eval_batches)
        for i in range(config.eval_batches):
            X, Y = get_batch(tokens, config.batch_size, config.context_length, device)
            logits = model(X)
            # Reshape for cross-entropy:
            # logits: (B, T, V) → (B*T, V)
            # targets: (B, T) → (B*T,)
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), Y.view(B * T))
            batch_losses[i] = loss.item()
        losses[split_name] = batch_losses.mean().item()

    model.train()
    return losses


# ───────── Text generation ─────────

@torch.no_grad()
def generate(
    model: CountryLyricsTransformer,
    vocab: dict,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> str:
    """
    Generate text from the model autoregressively.

    Uses temperature sampling (no top-k/top-p — keep it simple for in-training samples).
    """
    model.eval()

    char_to_id = vocab["char_to_id"]
    id_to_char = vocab["id_to_char"]
    max_context = model.config.max_seq_len

    # Encode the prompt into token IDs
    ids = [char_to_id[c] for c in prompt if c in char_to_id]
    if not ids:
        # Empty prompt: start from a newline or space (needs to be in vocab)
        ids = [char_to_id.get("\n", 0)]

    tokens = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)  # (1, T)

    for _ in range(max_new_tokens):
        # Crop context to fit model's max_seq_len
        context = tokens[:, -max_context:]

        # Forward pass → logits for the last position only
        logits = model(context)           # (1, T, V)
        logits = logits[:, -1, :]         # (1, V) — only the last position

        # Apply temperature
        logits = logits / temperature

        # Softmax to get probabilities, then sample
        probs = F.softmax(logits, dim=-1)  # (1, V)
        next_id = torch.multinomial(probs, num_samples=1)  # (1, 1)

        # Append to context
        tokens = torch.cat([tokens, next_id], dim=1)

    model.train()

    # Decode to string
    all_ids = tokens[0].tolist()
    return "".join(id_to_char[i] for i in all_ids)

# ───────── Logging ─────────

def setup_logging() -> logging.Logger:
    """Log to both console and file."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trainer")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(console_handler)
    return logger

# ───────── Optimizer construction ─────────

def build_optimizer(
    model: CountryLyricsTransformer,
    config: TrainConfig,
) -> torch.optim.Optimizer:
    """
    Construct AdamW optimizer with two parameter groups:
      - Weights (2D+ tensors): with weight decay
      - Biases and LayerNorm parameters (1D tensors): no weight decay

    This convention is standard for Transformer training.
    """
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Weight decay is applied only to weight matrices, not biases or LayerNorm
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.learning_rate,  # will be overridden by schedule at each step
        betas=(config.beta1, config.beta2),
    )
    return optimizer

# ───────── Checkpointing ─────────

def save_checkpoint(
    model: CountryLyricsTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    model_config: ModelConfig,
    train_config: TrainConfig,
    loss_history: list,
    ckpt_path: Path,
):
    """Save full training state to disk."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "model_config": model_config,
        "train_config": train_config,
        "loss_history": loss_history,
    }, ckpt_path)


def load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[CountryLyricsTransformer, torch.optim.Optimizer, int, ModelConfig, TrainConfig, list]:
    """
    Load a checkpoint and reconstruct model + optimizer.
    Returns everything needed to resume training.
    """
    # weights_only=False because we're loading our own trusted checkpoints
    # that include dataclass objects (not just tensors).
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_config = ckpt["model_config"]
    train_config = ckpt["train_config"]

    model = CountryLyricsTransformer(model_config).to(device)
    model.load_state_dict(ckpt["model_state"])

    optimizer = build_optimizer(model, train_config)
    optimizer.load_state_dict(ckpt["optimizer_state"])

    return model, optimizer, ckpt["step"], model_config, train_config, ckpt["loss_history"]

# ───────── Training loop ─────────

def train_loop(
    model: CountryLyricsTransformer,
    optimizer: torch.optim.Optimizer,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    vocab: dict,
    model_config: ModelConfig,
    train_config: TrainConfig,
    start_step: int,
    loss_history: list,
    device: torch.device,
    logger: logging.Logger,
):
    """Run the main training loop from start_step to train_config.num_steps."""

    model.train()
    step_times = []  # rolling window for steps/sec estimate
    t_last_log = time.time()

    for step in range(start_step, train_config.num_steps):
        t_step_start = time.time()

        # Update learning rate according to schedule
        lr = get_learning_rate(step, train_config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Get a batch, forward pass, compute loss
        X, Y = get_batch(
            train_tokens, train_config.batch_size, train_config.context_length, device
        )
        logits = model(X)
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.view(B * T, V), Y.view(B * T))

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Clip gradients for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_config.grad_clip)

        # Optimizer step
        optimizer.step()

        # Track timing
        step_times.append(time.time() - t_step_start)
        if len(step_times) > 100:
            step_times.pop(0)

        # Periodic logging of training loss
        if (step + 1) % train_config.log_interval == 0:
            avg_step_time = sum(step_times) / len(step_times)
            steps_per_sec = 1.0 / avg_step_time if avg_step_time > 0 else 0
            logger.info(
                f"step {step+1:>6d} / {train_config.num_steps} | "
                f"loss {loss.item():.4f} | "
                f"lr {lr:.2e} | "
                f"{steps_per_sec:.1f} it/s"
            )

        # Periodic evaluation on validation set
        if (step + 1) % train_config.eval_interval == 0:
            losses = estimate_loss(model, train_tokens, val_tokens, train_config, device)
            logger.info(
                f"  [eval] step {step+1} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | val perplexity {math.exp(losses['val']):.2f}"
            )
            loss_history.append({
                "step": step + 1,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
            })

        # Periodic text generation
        if (step + 1) % train_config.sample_interval == 0:
            sample = generate(
                model, vocab,
                prompt="[verse 1]\n",
                max_new_tokens=train_config.sample_length,
                temperature=train_config.sample_temperature,
                device=device,
            )
            logger.info(f"  [sample] step {step+1}:\n{sample}\n")

        # Periodic checkpointing
        if (step + 1) % train_config.checkpoint_interval == 0:
            ckpt_path = CHECKPOINT_DIR / f"ckpt_step_{step+1}.pt"
            save_checkpoint(
                model, optimizer, step + 1, model_config, train_config,
                loss_history, ckpt_path,
            )
            # Also update the "latest" symlink/copy
            latest_path = CHECKPOINT_DIR / "ckpt_latest.pt"
            save_checkpoint(
                model, optimizer, step + 1, model_config, train_config,
                loss_history, latest_path,
            )
            logger.info(f"  [checkpoint] saved {ckpt_path.name}")

    # Final checkpoint at end of training
    final_path = CHECKPOINT_DIR / f"ckpt_step_{train_config.num_steps}.pt"
    save_checkpoint(
        model, optimizer, train_config.num_steps, model_config, train_config,
        loss_history, final_path,
    )
    save_checkpoint(
        model, optimizer, train_config.num_steps, model_config, train_config,
        loss_history, CHECKPOINT_DIR / "ckpt_latest.pt",
    )
    logger.info(f"Training complete. Final checkpoint: {final_path.name}")

# ───────── Main ─────────

def main():
    parser = argparse.ArgumentParser(description="Train CountryLyricsTransformer")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from, or 'latest' for the most recent",
    )
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("Training run starting")
    logger.info("=" * 60)

    # Select device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Device: {device}")

    # Load tokenized data
    logger.info("Loading tokenized data")
    train_tokens, val_tokens, _test_tokens, vocab = load_tokens(DATA_DIR)
    logger.info(f"  Train tokens: {len(train_tokens):,}")
    logger.info(f"  Val tokens:   {len(val_tokens):,}")
    logger.info(f"  Vocab size:   {len(vocab['char_to_id'])}")

    # Build or load model + optimizer
    if args.resume:
        ckpt_path = (
            CHECKPOINT_DIR / "ckpt_latest.pt"
            if args.resume == "latest"
            else Path(args.resume)
        )
        if not ckpt_path.exists():
            logger.error(f"Checkpoint not found: {ckpt_path}")
            return
        logger.info(f"Resuming from {ckpt_path}")
        model, optimizer, start_step, model_config, train_config, loss_history = (
            load_checkpoint(ckpt_path, device)
        )
        logger.info(f"  Resumed at step {start_step}")
    else:
        logger.info("Starting fresh training run")
        # Adjust model_config to match actual vocab size from data
        vocab_size = len(vocab["char_to_id"])
        model_config = ModelConfig(vocab_size=vocab_size)
        train_config = TrainConfig()
        model = CountryLyricsTransformer(model_config).to(device)
        optimizer = build_optimizer(model, train_config)
        start_step = 0
        loss_history = []

    # Log configs and parameter count
    logger.info(f"Model parameters: {model.num_params():,}")
    logger.info(f"Model config: {model_config}")
    logger.info(f"Train config: {train_config}")

    # Run training
    try:
        train_loop(
            model, optimizer,
            train_tokens, val_tokens, vocab,
            model_config, train_config,
            start_step, loss_history,
            device, logger,
        )
    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Saving emergency checkpoint...")
        emergency_path = CHECKPOINT_DIR / "ckpt_interrupted.pt"
        save_checkpoint(
            model, optimizer, start_step, model_config, train_config,
            loss_history, emergency_path,
        )
        logger.info(f"Saved: {emergency_path.name}")


if __name__ == "__main__":
    main()