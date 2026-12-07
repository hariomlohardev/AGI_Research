import torch

from src.model import LSTM
from src.pipeline import PipeLine
from src.train import train
from src.eval import eval


# Config
NUM_WORKERS = 0
SPLIT = (0.8 , 0.1 , 0.1)

# file_path = 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# HYPER PARAMETERS
T = 8
B = 128
H = 64
E = 32
DROPOUT = 0.2

LR = 1e-2
W_DECAY = 1e-2

EPOCHS = 18


pipeline = PipeLine(T , B , NUM_WORKERS , SPLIT)
train_loader , val_loader , test_loader = pipeline.run()

VOCAB_SIZE = pipeline.VOCAB_SIZE

model = LSTM(H , B , E , VOCAB_SIZE , DROPOUT , DEVICE)

opt = torch.optim.AdamW(model.parameters() , lr = LR , weight_decay=W_DECAY)
loss_fn = torch.nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.MultiStepLR(opt , milestones = [10 ,15] , gamma=0.05)



## Traing runs :(

best = {
    "val_acc" : 0,
    "val_loss" : 0,
    "train_acc" : 0,
    "train_loss" : 0
}
best_state = None

for i in range(EPOCHS):
    train_loss , train_acc = train(model , train_loader , opt , loss_fn , DEVICE)
    val_loss , val_acc = eval(model , val_loader , loss_fn , DEVICE)
    
    scheduler.step()

    is_best = val_acc > best["val_acc"]
    if is_best:
        best_state = model.state_dict()

        best["val_acc"]  = val_acc
        best["val_loss"] = val_loss
        best["train_acc"] = train_acc
        best["train_loss"] = train_loss


    print(f"""
        EPOCH : {i}
        train_acc : {train_acc * 100 :.2f}             train_loss : {train_loss:.5f}
        val_acc : {val_acc * 100 :.2f} {"✅" if is_best else ""}              val_loss   : {val_loss:.5f}
        """)
    