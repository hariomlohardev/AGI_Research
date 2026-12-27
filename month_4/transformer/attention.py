import torch
import torch.nn as nn
from positions import RoPE


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_d, n_head,n_head_kv ,block_size , dtype = torch.float64):
        super().__init__()
        assert emb_d % n_head == 0
        assert n_head_kv > 0
        assert n_head % n_head_kv == 0
        
        self.emb_d = emb_d
        self.n_head = n_head
        self.block_size = block_size
        self.group = n_head // n_head_kv

        self.q = nn.Linear(in_features=emb_d , out_features= emb_d , bias=False, dtype=dtype)
        self.k = nn.Linear(
            emb_d, (emb_d // n_head) * n_head_kv,
            bias=False, dtype=dtype
        )

        self.v = nn.Linear(
            emb_d, (emb_d // n_head) * n_head_kv,
            bias=False, dtype=dtype
        )

        self.proj = nn.Linear(in_features=emb_d , out_features=emb_d , bias= False,dtype=dtype )

        self.rope = RoPE(emb_d//n_head,max_seq_len=block_size * 12 ,dtype=dtype)

        self.register_buffer("tril" , torch.tril(torch.ones(block_size,block_size)))

        self.keys_cache = None

        self.values_cache = None

        self.cache_len = 0

    def reset_cache(self):
        self.keys_cache = None
        self.values_cache = None
        self.cache_len = 0


    def forward(self, x, use_cache=False):
        B,T,emb_d = x.shape
        
        if not emb_d == self.emb_d:
            raise ValueError(f"the required emb dim is {self.emb_d} , but got {emb_d}")

        assert T <= self.block_size


        nh = self.n_head
        Dh = self.emb_d // nh

        q,k,v = self.q(x), self.k(x), self.v(x)

        q = q.view(B,T,nh,Dh).transpose(1,2) # (B,nh,T,Dh)
        k = k.view(B,T,nh // self.group,Dh).transpose(1,2) # (B,nh // self.group,T,Dh)
        v = v.view(B,T,nh // self.group,Dh).transpose(1,2) # (B,nh // self.group,T,Dh)

        if use_cache:
            start_pos = self.cache_len
            end_pos = start_pos + T

            q = self.rope(q, start_pos, end_pos)
            k = self.rope(k, start_pos, end_pos)

            if self.keys_cache is None:
                self.keys_cache = k
                self.values_cache = v
            else:
                self.keys_cache = torch.cat(
                    [self.keys_cache, k], dim=-2
                )
                self.values_cache = torch.cat(
                    [self.values_cache, v], dim=-2
                )

            self.cache_len = end_pos

            # Sliding window
            self.keys_cache = self.keys_cache[:, :, -self.block_size:, :]
            self.values_cache = self.values_cache[:, :, -self.block_size:, :]

            k = self.keys_cache
            v = self.values_cache

            key_len = k.shape[-2]
            key_start = end_pos - key_len

            key_positions = torch.arange(key_start, end_pos, device=x.device)
            query_positions = torch.arange(start_pos, end_pos, device=x.device)

            mask = (
                (key_positions[None, :] <= query_positions[:, None])
                &
                (key_positions[None, :] > query_positions[:, None] - self.block_size)
            )
        else:

            q,k = self.rope(q) , self.rope(k)
            mask = self.tril[:T,:T]

        k = k.repeat_interleave(self.group,dim=1)
        v = v.repeat_interleave(self.group,dim=1)
        
            
        wei = MultiHeadAttention._attention(k,q,v,Dh=Dh , mask=mask) # (B,nh,T,Dh)

        wei = wei.transpose(1,2).contiguous().view(B,T,nh*Dh) # (B,T,nh,Dh) ---> (B,T,nh*Dh)
        out = self.proj(wei)
        return out

    @staticmethod
    def _attention(k, q, v,Dh,mask=None):
        """Attention Calculation ..   """

        ## (B,nh,T,Dh)
        
        qk_t = q @ k.transpose(-1,-2) # (B,nh,T,Dh) @ (B,nh,Dh,T) ---> (B,nh,T,T)
        qk_scal = qk_t * Dh ** -0.5   # (B,nh,T,T)

        if mask is not None:
            qk_masked = qk_scal.masked_fill(mask == 0 , -torch.inf) # (B,nh,T,T)

        else:
            qk_masked = qk_scal
        
        scores = torch.softmax(qk_masked,dim=-1) # (B,nh,T,T)

        wei = scores @ v # (B,nh,T,T) @ (B,nh,T,Dh) ---> (B,nh,T,Dh)
        return wei 
       

