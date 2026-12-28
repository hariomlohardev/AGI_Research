import torch


from src.model import LSTM
from src.pipeline import PipeLine
from src.test import test
from config import *


pipeline = PipeLine(T , B , NUM_WORKERS , SPLIT, file_path=r"data\shakespear.txt")
train_loader , val_loader , test_loader = pipeline.run()

VOCAB_SIZE = pipeline.VOCAB_SIZE

model = LSTM(H , B , E , VOCAB_SIZE , DROPOUT , DEVICE)

loss_fn = torch.nn.CrossEntropyLoss()

loaded_dict = torch.load(r"output\shakespeare-LSTM.pth")

model.load_state_dict(loaded_dict["state_dict"])

test_loss , test_acc = test(model, test_loader ,loss_fn , DEVICE)

print(f"""
    Final model test acc : {test_acc * 100 :.2f}%
    Final model test loss : {test_loss:.5f}
""")
