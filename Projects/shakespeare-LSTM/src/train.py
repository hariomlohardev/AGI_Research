import torch
from .model import LSTM

def train(model:LSTM , train_loader , opt , loss_fn , DEVICE = "cpu"):
    model.train()

    all_loss = []
    correct_preds = 0
    total_preds = 0
    all_norms = []

    for xb ,yb in train_loader:

        model.reset_state()
        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        # zeroing the grads
        opt.zero_grad()

        # cal logits
        logits = model(xb)

        # cal loss
        loss = loss_fn(logits.permute(0,2,1) , yb)

        # cal accuracy
        preds = torch.argmax(logits, dim=-1)  # shape: (batch_size, seq_len)
        correct_preds += (preds == yb).sum().item()
        total_preds += yb.numel()  # Total number of elements in yb

        # backward pass
        loss.backward()

        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        all_norms.append(float(total_norm))

        # optimzer step 
        opt.step()

        # appending loss
        all_loss.append(loss.item())

    avg_norm = sum(all_norms) / len(all_norms)
    print(f"avg_grad_norm: {avg_norm:.3f}  max: {max(all_norms):.3f}")

    avg_loss = sum(all_loss) / len(all_loss)
    accuracy = correct_preds / total_preds
    return avg_loss, accuracy