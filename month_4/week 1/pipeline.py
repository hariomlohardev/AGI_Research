import numpy as np
import json


class PipeLine():
    def __init__(self , file_path= r"data\ai-girlfriend-dataset.json" , tvt_split = (0.8,0.1,0.1)):
        self.fp = file_path
        self.tvt_split = tvt_split

        self.data = self.load()

        self.train_data , self.val_data , self.test_data = self.split()

        self.train_QA = self.make_QA(self.train_data)

        self.bpt = None
        self.Xs = None
        self.ys = None
        self.bpt_build()
        ...

    def load(self):
        with open(self.fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def split(self):

        N = len(self.data)
        train_end = int(N * self.tvt_split[0])
        val_end = train_end + int(N * self.tvt_split[1])
        train_data = self.data[:train_end]
        val_data = self.data[train_end:val_end]
        test_data = self.data[val_end:]
        return train_data , val_data , test_data


    def make_QA(self , data):
        Questions = []
        Answers = []
        for qa in data:
            Questions.append(qa["question"])
            Answers.append(qa["answer"])

        return [Questions ,Answers]


    def bpt_build(self):
        from bpt import BPT
        train_QA = self.make_QA(self.train_data)

        txt_Q = " ".join(train_QA[0])
        txt_A = " ".join(train_QA[1])
        txt = txt_Q + txt_A 

        text = txt.split()
        letters = [char for word in text for char in word]

        self.bpt = BPT(letters, vocab_size=500)
        Xs = [self.bpt.encode(Q) for Q in train_QA[0]]
        ys = [self.bpt.encode(A) for A in train_QA[1]]
 
        self.Xs = Xs
        self.ys = ys