import torch

# Config
NUM_WORKERS = 0
SPLIT = (0.8 , 0.1 , 0.1)

# file_path = 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# HYPER PARAMETERS
T = 16
B = 128
H = 128
E = 128
DROPOUT = 0.2

LR = 1e-2
W_DECAY = 1e-3

EPOCHS = 15
