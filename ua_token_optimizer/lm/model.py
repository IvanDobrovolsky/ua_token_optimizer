"""A small Llama-style decoder: RMSNorm, rotary position embeddings, SwiGLU feed-forward and tied embeddings."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional


@dataclass
class Config:
    """The model's shape; every condition shares it except for the vocabulary size."""

    vocab_size: int = 32768
    n_layer: int = 8
    n_head: int = 8
    d_model: int = 512
    d_ff: int = 1408
    seq_len: int = 1024
    rope_theta: float = 10000.0
    tie_embeddings: bool = True


def device() -> str:
    """Return the Apple GPU if there is one, else the CPU."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned scale."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return x scaled to unit root mean square over the last dimension, times the learned scale."""
        return self.w * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).type_as(x)


def rope_cache(
    seq: int, dim: int, theta: float, on: torch.device | str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cosines and sines of the rotary angles for seq positions and dim channels."""
    inverse = 1.0 / (theta ** (torch.arange(0, dim, 2, device=on).float() / dim))
    angles = torch.outer(torch.arange(seq, device=on).float(), inverse)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of channels of x, shaped (batch, heads, positions, channels), by its position's angle."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None, : x.shape[2]], sin[None, None, : x.shape[2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    """Causal multi-head self-attention with rotary position embeddings."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.nh, self.hd = c.n_head, c.d_model // c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.o = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Return each position's attention output over the positions up to it."""
        b, t, c = x.shape
        q, k, v = (z.view(b, t, self.nh, self.hd).transpose(1, 2) for z in self.qkv(x).split(c, dim=2))
        y = functional.scaled_dot_product_attention(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, is_causal=True)
        return self.o(y.transpose(1, 2).contiguous().view(b, t, c))


class MLP(nn.Module):
    """The SwiGLU feed-forward layer."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.gate = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.up = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the gated projection of x."""
        return self.down(functional.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """A pre-norm transformer block: attention, then feed-forward, each added to its input."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.n1, self.attn = RMSNorm(c.d_model), Attention(c)
        self.n2, self.mlp = RMSNorm(c.d_model), MLP(c)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Return the block's output for x."""
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    """The decoder: embeddings, blocks, a final norm and the output head tied to the embeddings."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.head.weight = self.emb.weight
        self._cos = self._sin = None
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith(("o.weight", "down.weight")):  # residual projections, scaled down with depth
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        """Draw the weights of every linear and embedding layer from N(0, 0.02^2)."""
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self) -> int:
        """Return the number of parameters outside the embeddings."""
        return sum(p.numel() for p in self.parameters()) - self.emb.weight.numel()

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """Return the final normalized hidden states of the token ids idx, shaped (batch, positions, d_model)."""
        t = idx.shape[1]
        if self._cos is None or self._cos.shape[0] < t or self._cos.device != idx.device:
            self._cos, self._sin = rope_cache(
                max(t, self.cfg.seq_len),
                self.cfg.d_model // self.cfg.n_head,
                self.cfg.rope_theta,
                idx.device,
                torch.float32,
            )
        x = self.emb(idx)
        for block in self.blocks:
            x = block(x, self._cos, self._sin)
        return self.norm(x)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the logits of the next token at every position, and the mean cross-entropy if targets are given."""
        logits = self.head(self.hidden(idx))
        if targets is None:
            return logits, None
        return logits, functional.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
        )
