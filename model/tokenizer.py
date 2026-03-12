class SimpleTokenizer:
    def __init__(self):
        self.word2id = {"<UNK>":0}
        self.id2word = {0:"<UNK>"}

    def build_vocab(self, sentences):

        vocab = set()

        for sentence in sentences:
            words = sentence.lower().split()
            vocab.update(words)

        vocab = sorted(list(vocab))

        for i, word in enumerate(vocab, start=1):
            self.word2id[word] = i
            self.id2word[i] = word

    def encode(self, sentence):
        words = sentence.lower().split()
        return [self.word2id.get(word, 0) for word in words]

    def decode(self, ids):
        return " ".join(self.id2word[i] for i in ids)