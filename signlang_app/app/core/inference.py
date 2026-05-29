# ══════════════════════════════════════════════════════════════
# app/core/inference.py
# Preprocessor + Model inference for the PySide6 app
# ══════════════════════════════════════════════════════════════

import json
import math
import collections
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from app.config import (
    CHECKPOINT_PATH, MEAN_PATH, STD_PATH, SIGN_MAP_PATH,
    INPUT_DIM, D_MODEL, N_HEADS, N_LAYERS, D_FF,
    N_CLASSES, T_MAX, DROPOUT, CLIP_VALUE,
    SHOULDER_EPS,
    FACE_LANDMARKS, POSE_LANDMARKS,
    LEFT_HAND_LANDMARKS, RIGHT_HAND_LANDMARKS,
    DISPLAY_TOP_K, CONVERSATIONAL_SUBSET,
)


# ══════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE (must match training exactly)
# ══════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class ASLTransformerV11(nn.Module):
    """Production model: d_model=512, 6 layers, ~21M params."""

    def __init__(
        self,
        input_dim=690,
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        n_classes=250,
        max_len=64,
        dropout=0.3,
    ):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.cnn_block = nn.Sequential(
            nn.Conv1d(d_model, d_model,
                      kernel_size=3, padding=1),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model,
                      kernel_size=3, padding=1),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.cnn_norm = nn.LayerNorm(d_model)
        self.pos_encoding = PositionalEncoding(
            d_model, max_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            activation='gelu', batch_first=True,
            norm_first=True)
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_classes))

    def forward(self, x):
        padding_mask = (x == 0.0).all(dim=2)
        all_pad = padding_mask.all(dim=1)
        if all_pad.any():
            x = x.clone()
            x[all_pad, 0] = 1e-6
            padding_mask = (x == 0.0).all(dim=2)
        x = self.input_projection(x)
        residual = x
        x = self.cnn_block(
            x.transpose(1, 2)).transpose(1, 2)
        x = self.cnn_norm(x + residual)
        x = x.masked_fill(
            padding_mask.unsqueeze(2), 0.0)
        x = self.pos_encoding(x)
        x = self.transformer(
            x, src_key_padding_mask=padding_mask)
        real_mask = ~padding_mask
        real_counts = real_mask.sum(
            1, keepdim=True).float().clamp(1)
        x = (x * real_mask.unsqueeze(2).float()
             ).sum(1) / real_counts
        return self.classifier(x)

# ══════════════════════════════════════════════════════════════
# PREPROCESSOR
# ══════════════════════════════════════════════════════════════

class Preprocessor:
    """Converts MediaPipe results to (T_MAX, 690) window."""

    _IDX_LEFT_SHOULDER  = 51
    _IDX_RIGHT_SHOULDER = 52

    def __init__(self):
        self.mean = np.load(str(MEAN_PATH)).astype(np.float32)
        self.std  = np.load(str(STD_PATH)).astype(np.float32)

        self._buffer = collections.deque(
            [np.zeros(INPUT_DIM, dtype=np.float32)] * T_MAX,
            maxlen=T_MAX,
        )
        self._prev_pos = np.zeros(345, dtype=np.float32)

        self._landmark_spec = []
        for idx in FACE_LANDMARKS:
            self._landmark_spec.append(('face', idx))
        for idx in POSE_LANDMARKS:
            self._landmark_spec.append(('pose', idx))
        for idx in LEFT_HAND_LANDMARKS:
            self._landmark_spec.append(('left_hand', idx))
        for idx in RIGHT_HAND_LANDMARKS:
            self._landmark_spec.append(('right_hand', idx))

    def update(self, results) -> None:
        arr = np.full((115, 3), np.nan, dtype=np.float32)

        sources = {
            'face':       results.face_landmarks,
            'pose':       results.pose_landmarks,
            'left_hand':  results.left_hand_landmarks,
            'right_hand': results.right_hand_landmarks,
        }

        for i, (lm_type, lm_idx) in enumerate(self._landmark_spec):
            lm_list = sources[lm_type]
            if lm_list is None:
                continue
            lm = lm_list.landmark[lm_idx]
            arr[i] = [lm.x, lm.y, lm.z]

        arr = np.nan_to_num(arr, nan=0.0)

        l_sh = arr[self._IDX_LEFT_SHOULDER]
        r_sh = arr[self._IDX_RIGHT_SHOULDER]
        anchor = (l_sh + r_sh) / 2.0
        scale  = np.linalg.norm(l_sh - r_sh)
        scale  = max(scale, SHOULDER_EPS)
        arr = (arr - anchor) / scale

        pos = np.concatenate(
            [arr[:, 0], arr[:, 1], arr[:, 2]]
        ).astype(np.float32)

        vel = pos - self._prev_pos
        self._prev_pos = pos.copy()

        feature = np.concatenate([pos, vel]).astype(np.float32)
        self._buffer.append(feature)

    def get_window(self) -> np.ndarray:
        window = np.array(self._buffer, dtype=np.float32).copy()

        frame_is_real = (window != 0.0).any(axis=1)
        window[frame_is_real] -= self.mean
        window[frame_is_real] /= self.std
        np.clip(window, -CLIP_VALUE, CLIP_VALUE, out=window)
        window[~frame_is_real] = 0.0

        return window

    def reset(self):
        self._buffer = collections.deque(
            [np.zeros(INPUT_DIM, dtype=np.float32)] * T_MAX,
            maxlen=T_MAX,
        )
        self._prev_pos = np.zeros(345, dtype=np.float32)


# ══════════════════════════════════════════════════════════════
# WINDOW INFERENCE
# ══════════════════════════════════════════════════════════════

class WindowInference:
    """Runs model on a (64, 690) window."""

    def __init__(self, device: torch.device):
        self.device = device

        # Load sign map
        with open(str(SIGN_MAP_PATH)) as f:
            sign_map = json.load(f)
        self.idx_to_sign = {v: k for k, v in sign_map.items()}

        # Subset filter
        self.subset_indices = sorted([
            sign_map[s] for s in CONVERSATIONAL_SUBSET
            if s in sign_map
        ])

        # Load model
        print("[Inference] Loading model...")
        ckpt = torch.load(
            str(CHECKPOINT_PATH),
            map_location=device,
            weights_only=False,
        )

        config = ckpt.get('model_config', {})

        self.model = ASLTransformerV11(
            input_dim=config.get('input_dim', INPUT_DIM),
            d_model=config.get('d_model',   D_MODEL),
            n_heads=config.get('n_heads',   N_HEADS),
            n_layers=config.get('n_layers', N_LAYERS),
            d_ff=config.get('d_ff',         D_FF),
            n_classes=config.get('n_classes', N_CLASSES),
            max_len=config.get('max_len',   T_MAX),
            dropout=config.get('dropout',   DROPOUT),
        ).to(device)

        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[Inference] Model loaded: {n_params:,} params")
        print(f"[Inference] Epoch: {ckpt.get('epoch', '?')}")
        print(f"[Inference] Subset: {len(self.subset_indices)} signs")

    @torch.no_grad()
    def predict(self, window: np.ndarray):
        """
        Run inference on one window.
        Applies vocabulary filter and sign merges.

        Returns:
            sign_name:  str   — top-1 sign (merged if applicable)
            confidence: float — probability
            top_k:      list  — [(sign_name, prob), ...]
        """
        from app.config import EXCLUDED_SIGNS, SIGN_MERGES

        x = torch.from_numpy(window).unsqueeze(0).to(
            self.device)

        logits = self.model(x)
        probs  = torch.softmax(logits, dim=1)[0]

        # Sort all 250 classes by probability
        top_probs, top_idx = probs.topk(250)

        top_k = []
        for prob, idx in zip(top_probs, top_idx):
            sign = self.idx_to_sign.get(idx.item(), '')

            # Skip excluded signs
            if sign in EXCLUDED_SIGNS:
                continue

            # Apply merge
            sign = SIGN_MERGES.get(sign, sign)

            # Avoid duplicates from merging
            if any(s == sign for s, _ in top_k):
                continue

            top_k.append((sign, prob.item()))

            if len(top_k) >= DISPLAY_TOP_K:
                break

        if not top_k:
            return 'unknown', 0.0, [('unknown', 0.0)]

        sign_name  = top_k[0][0]
        confidence = top_k[0][1]

        return sign_name, confidence, top_k