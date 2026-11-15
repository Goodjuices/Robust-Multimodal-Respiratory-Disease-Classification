# src/models/cross_modal.py
import torch
import torch.nn as nn


class SimpleClinicalEncoder(nn.Module):
    """Temporary clinical encoder until the FT-Transformer is ready.

    Same interface as the agreed ClinicalEncoder:
      forward(values float[B, 4], missing bool[B, 4]) -> tokens [B, 4, d_model]
    values come from ClinicalPreprocessor.transform: standardized age,
    gender code (0-3), respiratory_condition (0/1), fever_muscle_pain (0/1).
    Missing fields are replaced by a learnable missing token per field.
    """

    def __init__(self, d_model, n_gender=4):
        super().__init__()
        self.age = nn.Linear(1, d_model)
        self.gender = nn.Embedding(n_gender, d_model)
        self.respiratory = nn.Embedding(2, d_model)
        self.fever = nn.Embedding(2, d_model)
        self.field_embedding = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.missing_token = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, values, missing):
        tokens = torch.stack([
            self.age(values[:, 0:1]),
            self.gender(values[:, 1].long()),
            self.respiratory(values[:, 2].long()),
            self.fever(values[:, 3].long()),
        ], dim=1)                                                   # [B, 4, d]
        missing_tokens = self.missing_token.unsqueeze(0).expand_as(tokens)
        tokens = torch.where(missing.unsqueeze(-1), missing_tokens, tokens)
        return self.norm(tokens + self.field_embedding)


class FeedForward(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class CrossModalBlock(nn.Module):
    """Bidirectional cross-attention between audio tokens and clinical tokens."""

    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.norm_audio = nn.LayerNorm(d)
        self.norm_clin = nn.LayerNorm(d)
        self.audio_to_clin = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.clin_to_audio = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ff_audio = FeedForward(d, dropout)
        self.ff_clin = FeedForward(d, dropout)

    def forward(self, audio, clin, audio_padding):
        a, c = self.norm_audio(audio), self.norm_clin(clin)
        # Each audio time step looks at the 4 clinical tokens: weights [B, T, 4]
        a_update, w_audio_to_clin = self.audio_to_clin(a, c, c, need_weights=True)
        # Each clinical token looks at the real (non-padded) audio steps: weights [B, 4, T]
        c_update, w_clin_to_audio = self.clin_to_audio(
            c, a, a, key_padding_mask=audio_padding, need_weights=True)
        audio = audio + a_update
        clin = clin + c_update
        audio = audio + self.ff_audio(audio)
        clin = clin + self.ff_clin(clin)
        return audio, clin, w_audio_to_clin, w_clin_to_audio


class CrossModalModel(nn.Module):
    """AST audio tokens + clinical field tokens fused by cross-modal attention."""

    def __init__(self, n_classes, audio_dim=768, max_steps=101, d_model=128,
                 n_heads=4, n_layers=1, dropout=0.2, proj_dim=64, clinical_encoder=None):
        super().__init__()
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim), nn.Linear(audio_dim, d_model), nn.Dropout(dropout))
        self.audio_pos = nn.Parameter(torch.randn(max_steps, d_model) * 0.02)
        self.clinical = clinical_encoder or SimpleClinicalEncoder(d_model)
        self.blocks = nn.ModuleList(
            [CrossModalBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(2 * d_model)
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_classes))
        self.projection = nn.Sequential(          # for the SupCon loss only
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim))

    def forward(self, audio, valid_steps, clin_values, clin_missing):
        n_steps = audio.shape[1]
        steps = torch.arange(n_steps, device=audio.device).unsqueeze(0)
        audio_padding = steps >= valid_steps.unsqueeze(1)          # True = padding

        a = self.audio_proj(audio) + self.audio_pos[:n_steps]
        c = self.clinical(clin_values, clin_missing)

        attention = []
        for block in self.blocks:
            a, c, w_a2c, w_c2a = block(a, c, audio_padding)
            attention.append({"audio_to_clin": w_a2c, "clin_to_audio": w_c2a})

        keep = (~audio_padding).unsqueeze(-1).float()
        audio_pooled = (a * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        clin_pooled = c.mean(dim=1)
        fused = self.norm(torch.cat([audio_pooled, clin_pooled], dim=1))
        return {
            "logits": self.classifier(fused),
            "embedding": self.projection(fused),
            "attention": attention,
        }