"""Shared temporal encoding, set attention, and invariant latent pooling.

This encoder emits a terminal-window representation. Bidirectional attention
inside an already as-of-filtered history is permitted. It must NOT be reused to
predict every internal timestamp with future patches visible.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class EncoderConfig:
    n_features: int = 8
    window: int = 64
    patch: int = 8
    width: int = 128
    heads: int = 4
    temporal_layers: int = 2
    latents: int = 32
    dropout: float = 0.0


class FinancialEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = None):
        super().__init__()
        self.cfg = cfg or EncoderConfig()
        c = self.cfg
        if c.window % c.patch or c.width % c.heads:
            raise ValueError("window must divide by patch, width by heads")
        self.market_patch = nn.Linear(2*c.patch*c.n_features, c.width)
        self.alpha_patch = nn.Linear(2*c.patch, c.width)
        self.fuse = nn.Linear(2*c.width, c.width)
        self.time_embedding = nn.Parameter(torch.randn(c.window//c.patch, c.width)*0.02)
        layer = nn.TransformerEncoderLayer(c.width, c.heads, 4*c.width,
                    dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, c.temporal_layers, enable_nested_tensor=False)
        self.cross_assets = nn.MultiheadAttention(c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.asset_norm = nn.LayerNorm(c.width)
        self.latent_query = nn.Parameter(torch.randn(c.latents, c.width)*0.02)
        self.pool = nn.MultiheadAttention(c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.output_norm = nn.LayerNorm(c.width)

    @staticmethod
    def _safe_key_mask(valid):
        # MultiheadAttention cannot softmax an all-masked row. Give an empty row
        # a zero dummy key; zero its output afterwards. Dummy is not a real asset.
        empty = ~valid.any(dim=-1)
        safe = valid.clone()
        safe[empty, 0] = True
        return ~safe, empty

    def _project_patches(self, market, observed, alpha, alpha_observed):
        c = self.cfg
        if market.ndim != 4:
            raise ValueError("market must be B,T,N,D")
        b, t, n, d = market.shape
        if t != c.window or d != c.n_features or n < 1:
            raise ValueError("market dimensions disagree with encoder config")
        if observed.shape != market.shape or alpha.shape != (b,t,n) or alpha_observed.shape != alpha.shape:
            raise ValueError("mask/alpha shapes disagree")
        observed = observed.bool() & torch.isfinite(market)
        alpha_observed = alpha_observed.bool() & torch.isfinite(alpha)
        # torch.where, not multiplication: NaN * 0 is still NaN.
        market = torch.where(observed, market, 0.0)
        alpha = torch.where(alpha_observed, alpha, 0.0)
        k = t//c.patch
        def patchify(x):
            return x.permute(0,2,1,3).reshape(b*n,k,-1)
        mv = patchify(torch.cat((market, observed.to(market.dtype)), dim=-1))
        av = patchify(torch.stack((alpha, alpha_observed.to(alpha.dtype)), dim=-1))
        valid = (observed.any(-1) | alpha_observed).permute(0,2,1).reshape(b*n,k,c.patch).any(-1)
        h = self.fuse(torch.cat((self.market_patch(mv), self.alpha_patch(av)), dim=-1))
        h = h + self.time_embedding.unsqueeze(0)
        h = torch.where(valid.unsqueeze(-1), h, 0.0)
        return h.reshape(b, n, k, c.width), valid.reshape(b, n, k)

    def _attend_temporal(self, h, valid):
        b, n, k, width = h.shape
        h = h.reshape(b * n, k, width)
        valid = valid.reshape(b * n, k)
        key_mask, _ = self._safe_key_mask(valid)
        h = self.temporal(h, src_key_padding_mask=key_mask)
        return torch.where(valid.unsqueeze(-1), h, 0.0).reshape(b, n, k, width)

    def _attend_assets(self, h, valid):
        b, k, n, width = h.shape
        h = h.reshape(b * k, n, width)
        valid = valid.reshape(b * k, n)
        key_mask, _ = self._safe_key_mask(valid)
        attended = self.cross_assets(h, h, h, key_padding_mask=key_mask, need_weights=False)[0]
        h = self.asset_norm(h + attended)
        return torch.where(valid.unsqueeze(-1), h, 0.0).reshape(b, k, n, width)

    def _pool_tokens(self, h, valid):
        b = h.shape[0]
        key_mask, empty = self._safe_key_mask(valid)
        q = self.latent_query.unsqueeze(0).expand(b,-1,-1)
        z = self.pool(q,h,h,key_padding_mask=key_mask,need_weights=False)[0]
        z = self.output_norm(z)
        # A wholly absent sample gets a canonical zero representation.
        return torch.where(empty[:,None,None], 0.0, z)

    def forward(self, market, observed, alpha, alpha_observed):
        h, valid = self._project_patches(market, observed, alpha, alpha_observed)
        h = self._attend_temporal(h, valid)
        valid = valid.transpose(1, 2)
        h = self._attend_assets(h.transpose(1, 2), valid)
        return self._pool_tokens(h.flatten(1, 2), valid.flatten(1, 2))


class _LastPatchEncoder(FinancialEncoder):
    def __init__(self, cfg, *, cross_assets_first: bool):
        super().__init__(cfg)
        self._cross_assets_first = cross_assets_first

    def forward(self, market, observed, alpha, alpha_observed):
        h, valid = self._project_patches(market, observed, alpha, alpha_observed)
        asset_valid = valid.transpose(1, 2)
        if self._cross_assets_first:
            h = self._attend_assets(h.transpose(1, 2), asset_valid)
            h = self._attend_temporal(h.transpose(1, 2), valid)
            return self._pool_tokens(h[:, :, -1], valid[:, :, -1])

        h = self._attend_temporal(h, valid)
        h = self._attend_assets(h.transpose(1, 2), asset_valid)
        return self._pool_tokens(h[:, -1], asset_valid[:, -1])


class MarketPanelEncoder(nn.Module):
    """Terminal-window panel encoder with cross-sectional standardization and bilinear lag mixing."""

    def __init__(self, cfg: EncoderConfig = None, *, cs_norm: bool = True, bilinear_temporal: bool = True):
        super().__init__()
        self.cfg = cfg or EncoderConfig()
        self.cs_norm = bool(cs_norm)
        self.bilinear_temporal = bool(bilinear_temporal)
        c = self.cfg
        if c.window % c.patch or c.width % c.heads:
            raise ValueError("Use a window divisible by patch and a width divisible by heads")
        k = c.window // c.patch
        self.market_patch = nn.Linear(2 * c.patch * c.n_features, c.width)
        self.alpha_patch = nn.Linear(2 * c.patch, c.width)
        streams = 4 if self.cs_norm else 2
        self.fuse = nn.Linear(streams * c.width, c.width)
        self.raw_norm = None if self.cs_norm else nn.LayerNorm(c.width)
        self.cross_assets = nn.MultiheadAttention(c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.asset_norm = nn.LayerNorm(c.width)

        lags = torch.arange(k, dtype=torch.float32)[:, None] - torch.arange(k, dtype=torch.float32)[None, :]
        slopes = 0.5 ** torch.arange(0, c.heads, dtype=torch.float32)
        self.lag_bias = nn.Parameter(-slopes[:, None, None] * lags.abs().unsqueeze(0))
        self.time_embedding = nn.Parameter(torch.randn(k, c.width) * 0.2)

        self.temporal_q = nn.Linear(c.width, c.width)
        self.temporal_k = nn.Linear(c.width, c.width)
        self.temporal_v = nn.Linear(c.width, c.width)
        self.temporal_out = nn.Linear(c.width, c.width)
        self.temporal_ffn = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 2 * c.width),
            nn.GELU(),
            nn.Linear(2 * c.width, c.width),
        )
        if self.bilinear_temporal:
            self.bi_cur = nn.Linear(c.width, c.width, bias=False)
            self.bi_lag = nn.Linear(c.width, c.width, bias=False)
            self.bi_proj = nn.Linear(c.width, c.width)

        latent_query = torch.empty(c.latents, c.width)
        nn.init.orthogonal_(latent_query)
        self.latent_query = nn.Parameter(latent_query)
        self.pool = nn.MultiheadAttention(c.width, c.heads, dropout=c.dropout, batch_first=True)
        self.output_norm = nn.LayerNorm(c.width)

    @staticmethod
    def _cs_standardize(h, valid):
        mask = valid.unsqueeze(-1)
        count = valid.sum(dim=2, keepdim=True).clamp(min=1).unsqueeze(-1).to(h.dtype)
        mean = torch.where(mask, h, 0.0).sum(dim=2, keepdim=True) / count
        centered = torch.where(mask, h - mean, 0.0)
        var = centered.square().sum(dim=2, keepdim=True) / count
        z = torch.where(mask & (var > 1e-8), centered * torch.rsqrt(var.clamp(min=1e-8)), 0.0)
        return z, torch.tanh(z)

    def forward(self, market, observed, alpha, alpha_observed):
        c = self.cfg
        if market.ndim != 4:
            raise ValueError("Use a 4D market tensor with shape B,T,N,D")
        b, t, n, d = market.shape
        if t != c.window or d != c.n_features or n < 1:
            raise ValueError("Use market dimensions matching EncoderConfig")
        if observed.shape != market.shape or alpha.shape != (b, t, n) or alpha_observed.shape != alpha.shape:
            raise ValueError("Use matching mask and alpha shapes")
        k = t // c.patch
        observed = observed.bool() & torch.isfinite(market)
        alpha_observed = alpha_observed.bool() & torch.isfinite(alpha)
        # torch.where, not multiplication: NaN * 0 is still NaN.
        market = torch.where(observed, market, 0.0)
        alpha = torch.where(alpha_observed, alpha, 0.0)

        mv = torch.cat((market, observed.to(market.dtype)), dim=-1).reshape(b, k, c.patch, n, 2 * d)
        mv = mv.permute(0, 1, 3, 2, 4).reshape(b, k, n, 2 * c.patch * d)
        av = torch.stack((alpha, alpha_observed.to(alpha.dtype)), dim=-1).reshape(b, k, c.patch, n, 2)
        av = av.permute(0, 1, 3, 2, 4).reshape(b, k, n, 2 * c.patch)
        valid = (observed.any(-1) | alpha_observed).reshape(b, k, c.patch, n).any(dim=2)

        m_emb = self.market_patch(mv)
        a_emb = self.alpha_patch(av)
        if self.cs_norm:
            m_z, m_tanh = self._cs_standardize(m_emb, valid)
            h = self.fuse(torch.cat((m_emb, a_emb, m_z, m_tanh), dim=-1))
        else:
            h = self.raw_norm(self.fuse(torch.cat((m_emb, a_emb), dim=-1)))
        h = torch.where(valid.unsqueeze(-1), h, 0.0)

        flat_h = h.reshape(b * k, n, c.width)
        flat_valid = valid.reshape(b * k, n)
        key_mask, _ = FinancialEncoder._safe_key_mask(flat_valid)
        attended = self.cross_assets(flat_h, flat_h, flat_h, key_padding_mask=key_mask, need_weights=False)[0]
        h = self.asset_norm(flat_h + attended).reshape(b, k, n, c.width)
        h = torch.where(valid.unsqueeze(-1), h, 0.0)

        h_asset = h.permute(0, 2, 1, 3)
        valid_asset = valid.permute(0, 2, 1)
        pos_h = torch.where(valid_asset.unsqueeze(-1), h_asset + self.time_embedding[None, None, :, :], 0.0)
        head_dim = c.width // c.heads
        q = self.temporal_q(pos_h).reshape(b * n, k, c.heads, head_dim).transpose(1, 2)
        key = self.temporal_k(pos_h).reshape(b * n, k, c.heads, head_dim).transpose(1, 2)
        val = self.temporal_v(h_asset).reshape(b * n, k, c.heads, head_dim).transpose(1, 2)

        scores = torch.matmul(q, key.transpose(-2, -1)) * (head_dim ** -0.5) + self.lag_bias.unsqueeze(0)
        strict_past = torch.tril(torch.ones(k, k, dtype=torch.bool, device=market.device), diagonal=-1)
        allowed = strict_past.unsqueeze(0) & valid_asset.reshape(b * n, 1, k)
        has_past = allowed.any(dim=-1)
        safe_allowed = allowed.clone()
        safe_allowed[~has_past, 0] = True
        scores = scores.masked_fill(~safe_allowed.unsqueeze(1), -1e9)
        weights = torch.softmax(scores, dim=-1)
        lag_ctx = torch.matmul(weights, val).transpose(1, 2).reshape(b, n, k, c.width)
        lag_ctx = torch.where((has_past.reshape(b, n, k) & valid_asset).unsqueeze(-1), lag_ctx, 0.0)

        out = h_asset + self.temporal_out(lag_ctx)
        if self.bilinear_temporal:
            out = out + self.bi_proj(self.bi_cur(h_asset) * self.bi_lag(lag_ctx))
        out = out + self.temporal_ffn(out)
        out = torch.where(valid_asset.unsqueeze(-1), out, 0.0)

        terminal = out[:, :, -1, :]
        term_valid = valid_asset[:, :, -1]
        pool_mask, empty = FinancialEncoder._safe_key_mask(term_valid)
        queries = self.latent_query.unsqueeze(0).expand(b, -1, -1)
        z = self.pool(queries, terminal, terminal, key_padding_mask=pool_mask, need_weights=False)[0]
        z = self.output_norm(z)
        return torch.where(empty[:, None, None], 0.0, z)


class NumericClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        d = encoder.cfg.width
        self.head = nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.Linear(d,2))

    def forward(self, **inputs):
        return self.head(self.encoder(**inputs).mean(dim=1))


def count_parameters(model):
    return {"total":sum(p.numel() for p in model.parameters()),
            "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad)}

