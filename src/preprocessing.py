import re
import joblib
import torch
from collections import Counter
from transformers import AutoTokenizer
from src.config import MAX_SEQUENCE_LENGTH, BILSTM_VOCAB_SIZE, BILSTM_DIR

class BiLSTMPreprocessor:
    def __init__(self, max_vocab_size=BILSTM_VOCAB_SIZE, max_len=MAX_SEQUENCE_LENGTH):
        self.max_vocab_size = max_vocab_size
        self.max_len = max_len
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.vocab = {self.pad_token: 0, self.unk_token: 1}
        self.is_fitted = False

    def clean_text(self, text):
        """Basic cleaning for BiLSTM: lowercase, strip extra whitespace, retain basic punctuation."""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s!?$£%]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize(self, text):
        cleaned = self.clean_text(text)
        return cleaned.split()

    def fit(self, texts):
        counter = Counter()
        for text in texts:
            tokens = self.tokenize(text)
            counter.update(tokens)
        
        most_common = counter.most_common(self.max_vocab_size - 2)
        for token, _ in most_common:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        
        self.is_fitted = True

    def transform_single(self, text):
        tokens = self.tokenize(text)
        seq = [self.vocab.get(tok, self.vocab[self.unk_token]) for tok in tokens]
        if len(seq) < self.max_len:
            seq = seq + [self.vocab[self.pad_token]] * (self.max_len - len(seq))
        else:
            seq = seq[:self.max_len]
        return seq

    def transform(self, texts):
        return [self.transform_single(t) for t in texts]

    def save(self, filepath=None):
        if filepath is None:
            filepath = BILSTM_DIR / "bilstm_preprocessor.joblib"
        joblib.dump({"vocab": self.vocab, "max_len": self.max_len}, filepath)

    @classmethod
    def load(cls, filepath=None):
        if filepath is None:
            filepath = BILSTM_DIR / "bilstm_preprocessor.joblib"
        data = joblib.load(filepath)
        preprocessor = cls(max_len=data["max_len"])
        preprocessor.vocab = data["vocab"]
        preprocessor.is_fitted = True
        return preprocessor


class TransformerPreprocessor:
    def __init__(self, model_name="distilbert-base-uncased", max_len=MAX_SEQUENCE_LENGTH):
        self.model_name = model_name
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(self, texts, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        
        encoding = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors=return_tensors
        )
        return encoding
