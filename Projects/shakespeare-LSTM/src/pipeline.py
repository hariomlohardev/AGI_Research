import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader


class PipeLine():
    def __init__(self , T=8 , batch_size=128 , NUM_WORKERS=0 , split = (0.8,0.1,0.1), file_path = r"D:\Claude code\curriculum-system\month_3\notebooks\week_4\project\shakespear.txt"):
        self.B = batch_size
        self.file_path = file_path
        self.NUM_WORKERS = NUM_WORKERS
        self.SPLIT = split
        self.T = T
        self.vocab_char = None
        self.VOCAB_SIZE = None
        self.stoi = {}
        self.itos = {}


    def _read(self, file_path):
        with open(file_path , "r") as file :
            text = file.read()
        return text


    def splits(self , text ):
        n = len(text)
        
        train_end = int(n * self.SPLIT[0])
        val_end = train_end + int(n * self.SPLIT[1])

        train = text[:train_end]
        val = text[train_end:val_end]
        test = text[val_end:]

        return train, val, test


    def run(self):

        text = self._read(self.file_path)
        train , val , test = self.splits(text)
        self._vocab_build(train)

        train_loader = self.data_prep(train)
        val_loader = self.data_prep(val)
        test_loader = self.data_prep(test)
        return train_loader , val_loader , test_loader


    def _vocab_build(self, train):
        self.vocab_char = sorted(set(train))
        self.unk_id = len(self.vocab_char)
        self.VOCAB_SIZE = len(self.vocab_char) + 1
        self.stoi = {char: idx for idx, char in enumerate(self.vocab_char)}
        self.itos = {idx: char for idx, char in enumerate(self.vocab_char)}
        self.itos[self.unk_id] = "?"

    @staticmethod
    def str_to_ids(stoi, unk_id ,  text):
        return [stoi.get(s, unk_id) for s in text]

    @staticmethod
    def ids_to_str(itos, ids:list ):
        out = ""
        for _id in ids:
            out += "".join(itos[_id])
        return out


    def data_prep(self , data):
        _ids = PipeLine.str_to_ids(self.stoi , self.unk_id , data)

        _xs = []
        _ys = []
        for i in range(len(_ids) - self.T):
            _xs.append(_ids[i:i+self.T])
            _ys.append(_ids[i+1:i+self.T+1])


        _dataset = TensorDataset(torch.tensor(_xs), torch.tensor(_ys))

        _loader = DataLoader(_dataset, batch_size=self.B, shuffle=True, drop_last=True ,num_workers=self.NUM_WORKERS)
        return _loader



if __name__ == "__main__":
    pip = PipeLine()
    print(pip.run())