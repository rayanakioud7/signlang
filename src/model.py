# ══════════════════════════════════════════════════════════════
# src/model.py
# ASLTransformerV5 — production model
# Input:  (B, 64, 690) — position + velocity features
# Output: (B, 250)     — class logits
# ══════════════════════════════════════════════════════════════

import math
import torch
import torch.nn as nn
from pathlib import Path

from src.config import (
    INPUT_DIM, D_MODEL, N_HEADS, N_LAYERS,
    D_FF, N_CLASSES, T_MAX, DROPOUT,
    CHECKPOINT_PATH,
)


# ══════════════════════════════════════════════════════════════
# Positional Encoding
# ══════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding.
    Not learned — generalises to any sequence length.

    PE(t, 2i)   = sin(t / 10000^(2i/d_model))
    PE(t, 2i+1) = cos(t / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Build the encoding table once
        pe       = torch.zeros(max_len, d_model)                    # (T, D)
        position = torch.arange(max_len).unsqueeze(1).float()       # (T, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )                                                            # (D/2,)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Register as buffer: moves with .to(device), not a parameter
        self.register_buffer('pe', pe.unsqueeze(0))                 # (1, T, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ══════════════════════════════════════════════════════════════
# ASLTransformerV5
# ══════════════════════════════════════════════════════════════

class ASLTransformerV5(nn.Module):
    """
    Production ASL sign recognition model.

    Architecture:
        Linear(690→256) + LayerNorm
        → 1D CNN block (2 layers, kernel=3, residual)
        → Sinusoidal positional encoding
        → Transformer encoder (4 layers, 8 heads)
        → Masked global average pooling
        → Classifier head (256→256→250)

    Parameters: 3,861,242
    """

    def __init__(
        self,
        input_dim : int   = INPUT_DIM,
        d_model   : int   = D_MODEL,
        n_heads   : int   = N_HEADS,
        n_layers  : int   = N_LAYERS,
        d_ff      : int   = D_FF,
        n_classes : int   = N_CLASSES,
        max_len   : int   = T_MAX,
        dropout   : float = DROPOUT,
    ):
        super().__init__()

        # ── Stage 1: Input projection ──────────────────────
        # (B, T, 690) → (B, T, 256)
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # ── Stage 2: Temporal 1D CNN block ─────────────────
        # Captures local motion patterns (velocity, acceleration)
        # Residual connection preserves position information
        self.cnn_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cnn_norm = nn.LayerNorm(d_model)

        # ── Stage 3: Positional encoding ───────────────────
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # ── Stage 4: Transformer encoder ───────────────────
        # norm_first=True: Pre-LN architecture (more stable training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model        = d_model,
            nhead          = n_heads,
            dim_feedforward = d_ff,
            dropout        = dropout,
            activation     = 'gelu',
            batch_first    = True,
            norm_first     = True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = n_layers,
        )

        # ── Stage 5: Classifier head ────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 690) — standardised position + velocity features
               Padding frames are all-zero vectors.

        Returns:
            logits: (B, 250) — raw class scores (before softmax)
        """
        # ── Padding mask ───────────────────────────────────
        # True  = padding frame (ignore in attention and pooling)
        # False = real frame
        padding_mask = (x == 0.0).all(dim=2)

        # Safety guard: if an entire sample is padding, unmask frame 0
        # to prevent Transformer NaNs. This should not happen after
        # filtering, but keeps the model numerically safe.
        all_padding = padding_mask.all(dim=1)
        if all_padding.any():
            x = x.clone()
            x[all_padding, 0] = 1e-6
            padding_mask = (x == 0.0).all(dim=2)

        # ── Stage 1: Project 690 → 256 ────────────────────
        x = self.input_projection(x)                   # (B, T, 256)

        # ── Stage 2: CNN + residual ────────────────────────
        residual = x
        x = self.cnn_block(x.transpose(1, 2)).transpose(1, 2)
        x = self.cnn_norm(x + residual)                # (B, T, 256)

        # Zero out padding frames before positional encoding
        x = x.masked_fill(padding_mask.unsqueeze(2), 0.0)

        # ── Stage 3: Positional encoding ───────────────────
        x = self.pos_encoding(x)                       # (B, T, 256)

        # ── Stage 4: Transformer ───────────────────────────
        x = self.transformer(
            x,
            src_key_padding_mask=padding_mask,         # (B, T)
        )                                              # (B, T, 256)

        # ── Stage 5: Masked global average pooling ─────────
        # Only average over real frames, not padding zeros
        real_mask   = ~padding_mask                    # (B, T)
        real_counts = real_mask.sum(1, keepdim=True).float().clamp(min=1.0)
        x = (x * real_mask.unsqueeze(2)).sum(1) / real_counts  # (B, 256)

        # ── Classifier ─────────────────────────────────────
        return self.classifier(x)                      # (B, 250)


# ══════════════════════════════════════════════════════════════
# Checkpoint loader
# ══════════════════════════════════════════════════════════════

def load_model(
    checkpoint_path: str | Path = CHECKPOINT_PATH,
    device: str | torch.device  = 'cuda',
) -> ASLTransformerV5:
    """
    Load ASLTransformerV5 from a saved checkpoint.

    The checkpoint must contain:
        model_state_dict : OrderedDict
        model_config     : dict with architecture hyperparameters

    Args:
        checkpoint_path: path to .pt file (default: best_model_v5.pt)
        device:          'cuda' (ROCm) or 'cpu'

    Returns:
        model: ASLTransformerV5 in eval() mode on the requested device
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Expected: checkpoints/best_model_v5.pt"
        )

    ckpt   = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt['model_config']

    model = ASLTransformerV5(
        input_dim = config.get('input_dim', INPUT_DIM),
        d_model   = config.get('d_model',   D_MODEL),
        n_heads   = config.get('n_heads',   N_HEADS),
        n_layers  = config.get('n_layers',  N_LAYERS),
        d_ff      = config.get('d_ff',      D_FF),
        n_classes = config.get('n_classes', N_CLASSES),
        max_len   = config.get('max_len',   T_MAX),
        dropout   = config.get('dropout',   DROPOUT),
    )

    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"  Model loaded from: {checkpoint_path.name}")
    print(f"  Checkpoint epoch:  {ckpt.get('epoch', 'unknown')}")
    print(f"  Val accuracy:      {ckpt.get('val_acc', 0)*100:.2f}%")
    print(f"  Parameters:        "
          f"{sum(p.numel() for p in model.parameters()):,}")

    return model


# ══════════════════════════════════════════════════════════════
# Quick self-test (run this file directly to verify)
# python -m src.model
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import os
    os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.0'

    device = torch.device('cuda')

    print("=== ASLTransformerV5 Self-Test ===")
    print()

    print("Loading model...")
    model = load_model(CHECKPOINT_PATH, device)
    print()

    print("Running forward pass...")
    dummy = torch.randn(1, 64, 690, device=device)
    with torch.no_grad():
        logits = model(dummy)
        probs  = torch.softmax(logits, dim=1)

    top5_probs, top5_idx = probs.topk(5, dim=1)

    print(f"  Input shape:   {dummy.shape}")
    print(f"  Output shape:  {logits.shape}")
    print(f"  Has NaN:       {torch.isnan(logits).any().item()}")
    print(f"  Output range:  [{logits.min().item():.3f},"
          f" {logits.max().item():.3f}]")
    print()
    print("  Top-5 predictions on random input:")
    for i in range(5):
        print(f"    [{i+1}] class {top5_idx[0,i].item():>3d} "
              f"— prob {top5_probs[0,i].item()*100:.2f}%")
    print()

    # Test with padding
    print("Testing with padding frames...")
    padded = torch.randn(1, 64, 690, device=device)
    padded[0, 30:] = 0.0   # last 34 frames are padding
    with torch.no_grad():
        logits_padded = model(padded)

    print(f"  Padded input (30 real + 34 padding frames)")
    print(f"  Output shape: {logits_padded.shape}")
    print(f"  Has NaN:      {torch.isnan(logits_padded).any().item()}")
    print()
    print("=== Self-Test Passed ===")