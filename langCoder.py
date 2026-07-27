"""
Transformer-Decoder based LangCoder: turns a continuous latent vector into a discrete message and back.

Architecture:
  latent [B,D] --> memory tokens [B,Lm,H]
  learned message queries [1,T,H] --msg_decoder (cross-attn over memory)--> message logits [B,T,V]
  message tokens (one-hot/soft) --token_embed--> rec_decoder (cross-attn over memory)
                                                --rec_head--> reconstructed latent [B,D]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def straight_through_onehot(probs: torch.Tensor):
    # Return (onehot_with_STE, argmax_ids) from probs in [B, T, V].
    ids = probs.argmax(dim=-1)  # [B, T]
    hard = F.one_hot(ids, num_classes=probs.size(-1)).float()  # [B, T, V]
    onehot = hard.detach() + probs - probs.detach()            # STE
    return onehot, ids


class LearnablePositionalEncoding(nn.Module):
    # Learned per-position embedding to a [B, L, D] sequence
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, dim)) # [1, L, D]
        nn.init.normal_(self.pe, std=0.02)
    def forward(self, x):
        # x: [B, L, D]
        L = x.size(1)
        return x + self.pe[:, :L]


class LangCoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        word_length: int,
        dictionary_size: int,
        hidden_size: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        tokenized_latent_len: int = 8,  # number of encoder tokens made from the latent
        use_soft_decode: bool = True,  # train decoder on soft tokens
        dropout: float = 0.1,
        autoregressive: bool = False,      # if True, apply causal mask on message queries
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.V = dictionary_size
        self.T = word_length
        self.H = hidden_size
        self.use_soft_decode = use_soft_decode
        self.autoregressive = autoregressive
        self.Lm = tokenized_latent_len

        # latent -> memory tokens [B,Lm,H]
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, tokenized_latent_len * hidden_size),
        )
        self.mem_pos = LearnablePositionalEncoding(tokenized_latent_len, hidden_size)
        self.tgt_queries = nn.Parameter(torch.randn(1, word_length, hidden_size) * 0.02)
        self.tgt_pos = LearnablePositionalEncoding(word_length, hidden_size)

        # decoder to produce message logits
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size, nhead=num_heads,
            dim_feedforward=dim_feedforward, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.msg_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.token_classifier = nn.Linear(hidden_size, dictionary_size)   # logits head

        # token embedding & reconstruction decoder
        self.token_embed = nn.Linear(dictionary_size, hidden_size)  # one-hot/soft -> H
        self.rec_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.rec_head = nn.Sequential(
            nn.LayerNorm(hidden_size * word_length),
            nn.Linear(hidden_size * word_length, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, latent_dim),
        )

    def _causal_mask(self, L: int, device):
        # lower-triangular: allow attending to <= current position
        return torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)

    def _build_memory(self, x: torch.Tensor):
        # Project one latent vector per batch item into `Lm` memory tokens used as cross-attention keys/values
        B = x.size(0)
        mem = self.in_proj(x).view(B, self.Lm, self.H)     # [B,Lm,H]
        mem = self.mem_pos(mem)
        return mem                                         # keys/values for cross-attn

    def encoder(self, x: torch.Tensor, sampling: bool = True, tau=0.5):
        """latent x [B,D] -> discrete message.

        Returns (probs, onehots, ids, memory):
          - probs:   [B,T,V] Gumbel-softmax samples during training
          - onehots: [B,T,V] hard one-hot version of `probs` with a straight-through
          - ids:     [B,T] the argmax symbol index at each position (human-readable message).
          - memory:  [B,Lm,H] returned so callers can re-use it for `decoder()`
        """
        B = x.size(0)
        memory = self._build_memory(x)                     # [B,Lm,H]

        tgt = self.tgt_queries.expand(B, self.T, -1)       # [B,T,H]
        tgt = self.tgt_pos(tgt)

        tgt_mask = self._causal_mask(self.T, x.device) if self.autoregressive else None
        dec_out = self.msg_decoder(tgt=tgt, memory=memory, tgt_mask=tgt_mask)  # [B,T,H]
        logits = self.token_classifier(dec_out)            # [B,T,V]

        if sampling and self.training:
            probs = F.gumbel_softmax(logits, tau=tau, hard=False)
        else:
            probs = F.softmax(logits, dim=-1)

        onehots, ids = straight_through_onehot(probs)
        return probs, onehots, ids, memory

    def decoder(self, tokens: torch.Tensor, memory: torch.Tensor):
        # message tokens [B,T,V] -> reconstructed latent [B,D].
        B, T, V = tokens.shape
        z = self.token_embed(tokens)                       # [B,T,H]
        dec = self.rec_decoder(tgt=z, memory=memory)       # [B,T,H]
        recon = self.rec_head(dec.reshape(B, T * self.H))  # [B,I]
        return recon

    def forward(self, x: torch.Tensor, sampling: bool = True):
        probs, onehots, ids, memory = self.encoder(x, sampling=sampling)
        tokens_for_decode = probs if (self.training and self.use_soft_decode) else onehots
        recons = self.decoder(tokens_for_decode, memory)
        return probs, onehots, ids, recons
