import torch
import torch.nn as nn
from attention import MultiHeadAttention

class FNN_GELU(nn.Module):
    def __init__(self, emb_d ,bias=False, dtype = torch.float64):
        super().__init__()
        H = 4*emb_d
        self.lin_in = nn.Linear(in_features=emb_d , out_features=H,bias=bias, dtype=dtype)
        self.lin_out = nn.Linear(in_features=H , out_features=emb_d,bias=bias, dtype=dtype)

        self.gelu = nn.GELU()

    def forward(self , x):
        x_in = self.lin_in(x)
        non_ln = self.gelu(x_in)
        x_out = self.lin_out(non_ln)
        return x_out



class FFN_SwiGLU(nn.Module):
    def __init__(self, emb_d,bias=False, dtype=torch.float64):
        super().__init__()
        H = 8*emb_d/3

        self.gate_proj = nn.Linear(emb_d, H, bias=bias,dtype=dtype)
        self.up_proj = nn.Linear(emb_d, H,bias=bias, dtype=dtype)
        self.down_proj = nn.Linear(H, emb_d,bias=bias, dtype=dtype)

    def forward(self, x):
        gate = self.gate_proj(x)
        value = self.up_proj(x)

        hidden = torch.nn.functional.silu(gate) * value

        return self.down_proj(hidden)

class Block(nn.Module):
    def __init__(self,emb_d, n_head, block_size,
                non_linearity="gelu", norm = "ln", eps =1e-5, norm_pos = "pre",
                masked=True, bias=False, dtype = torch.float64):
        super().__init__()

        assert norm in ("ln", "rs"), f"norm must be 'ln' or 'rs', got {norm!r}"
        assert non_linearity in ("gelu", "swiglu"), f"Unknown non_linearity: {non_linearity!r}"
        assert norm_pos in ("pre", "post"), f"Unknown norm_pos: {norm_pos!r}"

        self.masked = masked
        self.norm_pos = norm_pos

        norm_cls = nn.LayerNorm if norm == "ln" else nn.RMSNorm

        self.mha = MultiHeadAttention(emb_d,n_head,block_size,dtype)
        self.norm1 = norm_cls(emb_d, eps=eps, dtype=dtype)

        self.ffn = FNN_GELU(emb_d, bias=bias,dtype=dtype) if non_linearity == "gelu" else FFN_SwiGLU(emb_d, bias=bias, dtype=dtype)
        self.norm2 = norm_cls(emb_d, eps=eps, dtype=dtype)


    def forward(self,x,use_cache=False):
        if self.norm_pos == "pre":
            x = x + self.mha(self.norm1(x), masked=self.masked, use_cache=use_cache)
            x = x + self.ffn(self.norm2(x))
        else:
            x = self.norm1(x + self.mha(x, masked=self.masked, use_cache=use_cache))
            x = self.norm2(x + self.ffn(x))
        return x

    def reset_cache(self):
        self.mha.reset_cache()

