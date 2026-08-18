import pytest
from src.preprocessing import BiLSTMPreprocessor, TransformerPreprocessor

def test_bilstm_preprocessor_clean_and_fit():
    preprocessor = BiLSTMPreprocessor(max_vocab_size=100, max_len=10)
    sample_texts = ["Hello world! Free prize here.", "Call me back later."]
    preprocessor.fit(sample_texts)
    
    assert preprocessor.is_fitted
    assert "hello" in preprocessor.vocab
    assert "prize" in preprocessor.vocab

def test_bilstm_preprocessor_transform():
    preprocessor = BiLSTMPreprocessor(max_vocab_size=100, max_len=10)
    sample_texts = ["Hello world!"]
    preprocessor.fit(sample_texts)
    
    seqs = preprocessor.transform(["Hello world! Unknown text"])
    assert len(seqs) == 1
    assert len(seqs[0]) == 10  # max_len padding

def test_transformer_preprocessor_encode():
    preprocessor = TransformerPreprocessor(model_name="distilbert-base-uncased", max_len=16)
    encodings = preprocessor.encode(["Test SMS message."])
    
    assert "input_ids" in encodings
    assert "attention_mask" in encodings
    assert encodings["input_ids"].shape == (1, 16)
