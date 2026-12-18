import torch


def train(model , train_loader , opt , loss_fn , DEVICE = "cpu"):
    model.train()

    all_loss = []
    correct_preds = 0
    total_preds = 0
    all_norms = []

    for xb ,yb in train_loader:

        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        # zeroing the grads
        opt.zero_grad()

        # cal logits
        logits = model(xb)

        # cal loss
        B, T, C = logits.shape
        loss = loss_fn(logits.view(B * T, C), yb.view(B * T))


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




@torch.no_grad()
def eval(model , val_loader  , loss_fn , DEVICE = "cpu"):
    model.eval()

    all_loss = []
    correct_preds = 0
    total_preds = 0


    for xb,yb in val_loader:
        xb , yb = xb.to(DEVICE) , yb.to(DEVICE)

        logits = model(xb)

        B, T, C = logits.shape
        loss = loss_fn(logits.view(B * T, C), yb.view(B * T))

        preds = torch.argmax(logits, dim=-1)  # shape: (batch_size, seq_len)
        correct_preds += (preds == yb).sum().item()
        total_preds += yb.numel()  # Total number of elements in yb


        all_loss.append(loss.item())


    avg_loss = avg_loss = sum(all_loss) / len(all_loss)
    accuracy = correct_preds / total_preds
    return avg_loss, accuracy