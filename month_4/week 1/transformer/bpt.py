import copy


class BPT:
    def __init__(self, letters, vocab_size=100):
        self.letters = copy.deepcopy(letters)
        self.VOCAB_SIZE = vocab_size
        self.unique_letters = sorted(set(letters))
        self.stoi = {}
        self.merges = {}
        self.itos = {}

        self._build_stoi()
        self.build_vocab()

    def _build_stoi(self):
        self.stoi = {char: idx for idx, char in enumerate(self.unique_letters)}
        if ' ' not in self.stoi:
            self.stoi[' '] = len(self.stoi)
        if '<unk>' not in self.stoi:
            self.stoi['<unk>'] = len(self.stoi)

    def build_vocab(self):
        # Convert characters to integer IDs before merging
        ids = [self.stoi[ch] for ch in self.letters]

        while len(self.stoi) < self.VOCAB_SIZE:
            vocab = {}
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                vocab[pair] = vocab.get(pair, 0) + 1

            if not vocab:
                break

            top_pair = max(vocab, key=vocab.get)
            new_id = len(self.stoi)
            self.stoi[top_pair] = new_id
            self.merges[top_pair] = new_id

            # Replace all occurrences of top_pair with new_id
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == top_pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        # Build reverse lookup table for decoding
        self.itos = {idx: ch for ch, idx in self.stoi.items() if isinstance(ch, str)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda x: x[1]):
            self.itos[idx] = self.itos[p0] + self.itos[p1]

    def encode(self, text):
        unk_id = self.stoi['<unk>']
        ids = [self.stoi.get(ch, unk_id) for ch in text]

        for pair, new_id in sorted(self.merges.items(), key=lambda x: x[1]):
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)
