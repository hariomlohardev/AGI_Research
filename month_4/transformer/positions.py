
import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000, dtype=torch.float64):
        super().__init__()

        assert dim % 2 == 0

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        self.register_buffer("sin_cache", self._build_cache(dtype)[0])
        self.register_buffer("cos_cache", self._build_cache(dtype)[1])

    def forward(self, x, start_pos=0, end_pos=None):

        if self.dim != x.shape[-1]:
            raise ValueError(
                f"req dim is {self.dim} but given {x.shape[-1]}"
            )

        T = x.shape[2]

        if end_pos is None:
            end_pos = start_pos + T

        if end_pos - start_pos != T:
            raise ValueError("Position range must match sequence length")

        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError("Position range exceeds RoPE cache")

        sin = self.sin_cache[start_pos:end_pos][None, None, :, :]
        cos = self.cos_cache[start_pos:end_pos][None, None, :, :]
        
        return self.apply_rotary(x, sin, cos)


    def _build_cache(self, dtype):
        t = torch.arange(0, self.dim, 2, dtype=dtype)
        theta = self.base ** (-t / self.dim)

        k = torch.arange(0, self.max_seq_len, dtype=dtype)

        alpha = torch.outer(k, theta)

        sin = torch.sin(alpha)
        cos = torch.cos(alpha)

        return sin, cos

    @staticmethod
    def apply_rotary(x, sin, cos):
        B, nh, T, Dh = x.shape

        x = x.reshape(B, nh, T, Dh // 2, 2)

        x0 = x[..., 0]
        x1 = x[..., 1]

        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos

        return torch.stack([out0, out1], dim=-1).reshape(B, nh, T, Dh)



