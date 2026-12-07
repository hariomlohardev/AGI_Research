import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, H, B, E, VOCAB_SIZE, DROPOUT_P, DEVICE="cpu"):
        super().__init__()
        self.device = DEVICE
        self.H = H
        self.B = B

        # embading
        self.emb = nn.Embedding(VOCAB_SIZE ,E , device=DEVICE)
        self.emb_drop = nn.Dropout(DROPOUT_P)

        self.lstm = nn.LSTM(E , H , batch_first=True , device=DEVICE)

        self.hx = torch.randn(B, H , device=DEVICE)  # (batch, hidden_size)
        self.cx = torch.randn(B, H , device=DEVICE)

        self.norm = nn.LayerNorm(H, device=DEVICE)

        self.out_drop = nn.Dropout(DROPOUT_P)

        self.lm_head = nn.Linear(H, VOCAB_SIZE , device=DEVICE)

        self.reset_state()

    def reset_state(self):
        # Call this at the start of every new epoch or independent document
        self.hx = torch.zeros(1, self.B, self.H, device=self.device)
        self.cx = torch.zeros(1, self.B, self.H, device=self.device)

    def reset_for_gen(self):
        # Call this at the start of every new epoch or independent document
        self.hx = torch.zeros(1, 1, self.H, device=self.device)
        self.cx = torch.zeros(1, 1, self.H, device=self.device)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        self.eval()
        self.reset_for_gen()

        if idx.dim() == 1:
            idx = idx.unsqueeze(0)

        if idx.size(1) > 1:
            _ = self.forward(idx[:, :-1])

        curr_token = idx[:, -1:]  # shape: (1, 1)

        for _ in range(max_new_tokens):
            logits = self.forward(curr_token)          # shape: (1, 1, VOCAB_SIZE)
            logits = logits[:, -1, :] / temperature    # shape: (1, VOCAB_SIZE)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # shape: (1, 1)

            idx = torch.cat((idx, next_token), dim=1)
            curr_token = next_token

        self.train()

        return idx.squeeze(0)


    def forward(self, x):
        z = self.emb_drop(self.emb(x))

        # Pass stored state in, and overwrite it with the new state
        z, (new_hx, new_cx) = self.lstm(z, (self.hx, self.cx))

        # Detach from the computation graph so gradients don't accumulate forever
        self.hx = new_hx.detach()
        self.cx = new_cx.detach()

        z = self.norm(z)
        z = self.out_drop(z)

        return self.lm_head(z)

