import torch
import torch.nn as nn


class Config:
    batch_size: int = 4
    block_size: int = 256
    embed_dim: int = 64
    scale: int = 4
    num_heads: int = 4
    drop_p: float = 0.5
    bias: bool = False
    temperature: float = 1.0


class MLP(nn.Module):

    def __init_f_(self, in_dim: int, out_dim: int, scale: int = 4, drop_p: float = 0.5, bias: bool = False):
        super().__init__()
        if not out_dim: out_dim = in_dim
        self.fc_1 = nn.Linear(in_dim, in_dim*scale, bias=bias)
        self.act = nn.GELU()
        self.fc_2 = nn.Linear(in_dim*scale, out_dim, bias=bias)
        self.drop = nn.Dropout(drop_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_1(x)
        x = self.act(x)
        x = self.fc_2(x)
        if self.training: return self.drop(x)
        return x


class SelfAttention(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        self.inner = cfg.embed_dim * cfg.scale
        self.heads = cfg.num_heads
        self.head_dim = self.inner // self.heads
        self.scale = 1 / (torch.sqrt(self.inner))
        self.temperature = cfg.temperature

        self.qkv = nn.Linear(cfg.embed_dim, 3*self.inner, bias=cfg.bias)
        self.softmax = nn.Softmax(self.inner)
        self.attn_drop = nn.Dropout(cfg.drop_p)
        
        self.out_proj = nn.Linear(self.inner, cfg.embed_dim, bias=False)
        self.out_drop = nn.Dropout(cfg.drop_p)

    def mask(self, b: int, t: int) -> torch.Tensor:
        return torch.tril(torch.ones(t,t)).unsqueeze(0).repeat(b, 1, 1)

    def self_attention(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        # x: (b,t,d) -> (b,H,t,dH)
        b, t, _ = x.shape
        mask = mask(b, t)
        Q, K, V = self.qkv(x).chunk(3, dim=-1)
        if self.training: self.drop()
        Q: torch.Tensor = Q.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)  # (b,t,d) -> (b,t,H,dH) -> (b,H,t,dH)
        K: torch.Tensor = K.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        V: torch.Tensor = V.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn = Q @ K.transpose(-2, -1)
        attn = attn * self.scale
        attn = attn * self.temperature
        if causal:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        attn = attn @ V     # attn: (b,H,t,dH)
        attn = attn.transpose(1, 2).reshape(b,t,self.inner)  # attn: (b,H,t,dH) -> (b,t,H,dH) -> (b,t,d)
        return self.out_drop(self.out_proj(attn))

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        return self.causal_self_attention(x, causal=causal)


class AttentionBlock(nn.Module):

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_1 = nn.RMSNorm((cfg.batch_size, cfg.block_size, cfg.embed_dim))
        self.attn = SelfAttention(cfg.embed_dim, cfg.num_heads, cfg.scale, cfg.temperature, bias=cfg.bias)

        self.ln_2 = nn.RMSNorm((cfg.batch_size, cfg.block_size, cfg.embed_dim))
        self.mlp = MLP(cfg.embed_dim, scale=cfg.scale, drop_p=cfg.drop_p, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

thing = MLP(4, 4, 2)

x = torch.randn((4, 4))

print(thing(x))