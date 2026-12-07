import torch 
from .model import LSTM


@torch.no_grad()
def test(model:LSTM , test_loader  , loss_fn , DEVICE = "cpu"):
    model.eval()

    all_loss = []
    correct_preds = 0
    total_preds = 0


    for xb,yb in test_loader:
        model.reset_state()
        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        logits = model(xb)

        loss = loss_fn(logits.permute(0 , 2 , 1) , yb)

        preds = torch.argmax(logits, dim=-1)  # shape: (batch_size, seq_len)
        correct_preds += (preds == yb).sum().item()
        total_preds += yb.numel()  # Total number of elements in yb


        all_loss.append(loss.item())


    avg_loss = avg_loss = sum(all_loss) / len(all_loss)
    accuracy = correct_preds / total_preds
    return avg_loss, accuracy