"""
Transformer language model architecture for character-level country lyrics.

This file defines the model only — no training, no data loading.
Designed to be imported by train.py and generate.py.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ───────── Configuration ─────────

@dataclass
class ModelConfig:
    """Hyperparameters that define the model architecture."""
    vocab_size: int = 60
    embed_dim: int = 384           # was 192
    num_heads: int = 6             # unchanged (384 / 6 = 64 head_dim)
    num_blocks: int = 8            # was 6
    ff_mult: int = 4               # unchanged
    max_seq_len: int = 512         # was 256
    dropout: float = 0.15          # was 0.10

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    def __post_init__(self):
        assert self.embed_dim % self.num_heads == 0, (
            f"embed_dim ({self.embed_dim}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )


# ───────── Multi-head causal self-attention ─────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask.
    Each position attends only to earlier positions (and itself).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.embed_dim = config.embed_dim

        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.max_seq_len, config.max_seq_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.embed_dim, dim=2)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_scores = attn_scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float('-inf')
        )

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = attn_weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return out


# ───────── Feedforward sublayer ─────────

class FeedForward(nn.Module):
    """Per-position feedforward network."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_dim = config.ff_mult * config.embed_dim
        self.fc1 = nn.Linear(config.embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

# ───────── Transformer block ─────────

class TransformerBlock(nn.Module):
    """
    One Transformer block (Pre-LN variant, modern standard).

    Architecture:
      x = x + attention(LayerNorm(x))
      x = x + feedforward(LayerNorm(x))

    Two LayerNorms, two sublayers, two residual connections.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) → (B, T, C)"""
        x = x + self.attn(self.ln1(x))   # residual + attention sublayer
        x = x + self.ffn(self.ln2(x))    # residual + feedforward sublayer
        return x
    
# ───────── Full language model ─────────

class CountryLyricsTransformer(nn.Module):
    """
    Character-level Transformer language model.

    Forward pass:
      token IDs (B, T)
        → token embeddings + positional embeddings (B, T, C)
        → N × TransformerBlock (B, T, C)
        → final LayerNorm (B, T, C)
        → output projection to vocab logits (B, T, V)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token and positional embeddings (thread 4)
        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.emb_dropout = nn.Dropout(config.dropout)

        # Stack of N Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_blocks)
        ])

        # Final LayerNorm before output projection (stabilizes the last layer)
        self.final_ln = nn.LayerNorm(config.embed_dim)

        # Output projection: (B, T, C) → (B, T, V)
        self.output_proj = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Initialize weights with small random values (GPT-2 convention)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Initialize weights. Small normal for Linear/Embedding, defaults for LayerNorm."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids: (B, T) integer token IDs (dtype long / int64)
        returns: (B, T, V) logits
        """
        B, T = token_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds model's max_seq_len {self.config.max_seq_len}"
        )

        # Compute positional indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=token_ids.device)  # (T,)

        # Embed and combine
        tok = self.token_emb(token_ids)       # (B, T, C)
        pos = self.pos_emb(positions)          # (T, C), broadcasts to (B, T, C)
        x = self.emb_dropout(tok + pos)

        # Pass through stack of Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final norm + output projection
        x = self.final_ln(x)
        logits = self.output_proj(x)           # (B, T, V)
        return logits

    def num_params(self) -> int:
        """Count learnable parameters (excludes buffers like the causal mask)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    # ───────── Test harness ─────────

def _smoke_test():
    """Quick sanity test: instantiate model, run forward pass, check shapes."""
    print("=" * 60)
    print("Model smoke test")
    print("=" * 60)

    # Pick the best available device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Build the model with default config
    config = ModelConfig()
    print(f"\nConfig:")
    for field, value in config.__dict__.items():
        print(f"  {field}: {value}")
    print(f"  head_dim: {config.head_dim}")

    model = CountryLyricsTransformer(config).to(device)
    n_params = model.num_params()
    print(f"\nTotal parameters: {n_params:,}")
    print(f"Approx memory (fp32): {n_params * 4 / (1024*1024):.1f} MB")

    # Parameter breakdown by component
    print("\nParameters by component:")
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if module_params > 0:
            print(f"  {name}: {module_params:,}")

    # Run a forward pass with random integer token IDs
    print("\nForward pass test:")
    B, T = 4, 128
    dummy_tokens = torch.randint(0, config.vocab_size, (B, T), device=device)
    print(f"  Input shape: {dummy_tokens.shape}, dtype: {dummy_tokens.dtype}")

    model.eval()  # disable dropout for the test
    with torch.no_grad():
        logits = model(dummy_tokens)

    print(f"  Output shape: {logits.shape}, dtype: {logits.dtype}")
    print(f"  Output device: {logits.device}")

    # Verify expected output shape
    expected_shape = (B, T, config.vocab_size)
    assert logits.shape == expected_shape, (
        f"Shape mismatch: got {logits.shape}, expected {expected_shape}"
    )
    print(f"  ✓ Output shape matches expected {expected_shape}")

    # Verify logits are finite (not NaN or inf, which would indicate a bug)
    assert torch.isfinite(logits).all(), "Found non-finite values in logits"
    print(f"  ✓ All logits are finite")

    print("\nSmoke test passed!")


if __name__ == "__main__":
    _smoke_test()

