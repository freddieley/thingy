import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    batch_size: int = 4
    block_size: int = 256
    embed_dim: int = 128
    scale: int = 4
    num_heads: int = 4
    drop_p: float = 0.5
    temperature: float = 1.0
    bias: bool = False


class MLP(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        inner = cfg.embed_dim * cfg.scale
        self.fc_1 = nn.Linear(cfg.embed_dim, inner, bias=cfg.bias)
        self.act = nn.GELU()
        self.fc_2 = nn.Linear(inner, cfg.embed_dim, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.drop_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_1(x)
        x = self.act(x)
        x = self.fc_2(x)
        if self.training: return self.drop(x)
        return x


class SelfAttention(nn.Module):

    def __init__(self, cfg: Config, is_causal: bool = True):
        super().__init__()
        self.inner = cfg.embed_dim * cfg.scale
        self.is_causal = is_causal
        self.heads = cfg.num_heads
        self.head_dim = self.inner // self.heads
        self.scale = 1 / (math.sqrt(self.inner))
        self.temperature = cfg.temperature

        self.qkv = nn.Linear(cfg.embed_dim, 3*self.inner, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.drop_p)
        
        self.out_proj = nn.Linear(self.inner, cfg.embed_dim, bias=False)
        self.out_drop = nn.Dropout(cfg.drop_p)

    def mask(self, b: int, t: int) -> torch.Tensor:
        return torch.tril(torch.ones(t,t)).unsqueeze(0).repeat(b, 1, 1)

    def self_attention(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b,t,d) -> (b,H,t,dH)
        b, t, _ = x.shape
        mask = self.mask(b, t)
        Q, K, V = self.qkv(x).chunk(3, dim=-1)
        Q: torch.Tensor = Q.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)  # (b,t,d) -> (b,t,H,dH) -> (b,H,t,dH)
        K: torch.Tensor = K.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        V: torch.Tensor = V.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn = Q @ K.transpose(-2, -1)
        attn = attn * self.scale
        attn = attn * self.temperature
        if self.is_causal:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        attn = attn @ V     # attn: (b,H,t,dH)
        attn = attn.transpose(1, 2).reshape(b,t,self.inner)  # attn: (b,H,t,dH) -> (b,t,H,dH) -> (b,t,d)
        return self.out_drop(self.out_proj(attn))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attention(x)


class AttentionBlock(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_1 = nn.RMSNorm((cfg.batch_size, cfg.block_size, cfg.embed_dim))
        self.attn = SelfAttention(cfg)

        self.ln_2 = nn.RMSNorm((cfg.batch_size, cfg.block_size, cfg.embed_dim))
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

cfg = Config()
thing = AttentionBlock(cfg)

x = torch.randn((cfg.batch_size, cfg.block_size, cfg.embed_dim))
y = torch.randn_like(x)

pred = thing(x)
loss = F.cross_entropy(pred, y)
loss.backward()
print(pred, loss)
