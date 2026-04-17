import pytest
import sys
sys.path.append('../src')
from preprocess import (
    clean_text, build_tokenizer,
    texts_to_padded_sequences, encode_labels, MAX_LEN
)

# ── clean_text tests ─────────────────────────────────────

def test_clean_text_lowercases():
    assert clean_text("HELLO WORLD") == "hello world"

def test_clean_text_removes_urls():
    result = clean_text("Visit http://example.com for more")
    assert "http" not in result

def test_clean_text_removes_punctuation():
    result = clean_text("Great product!!!")
    assert "!" not in result

def test_clean_text_handles_empty_string():
    assert clean_text("") == ""

def test_clean_text_handles_only_punctuation():
    result = clean_text("!!! ???")
    assert result.strip() == ""

# ── tokenizer tests ──────────────────────────────────────

@pytest.fixture
def sample_tokenizer():
    texts = ["I love this product", "This is terrible", "It is okay"]
    return build_tokenizer(texts)

def test_tokenizer_builds_vocabulary(sample_tokenizer):
    assert len(sample_tokenizer.word_index) > 0

def test_tokenizer_has_oov_token(sample_tokenizer):
    assert '<OOV>' in sample_tokenizer.word_index

def test_tokenizer_handles_unknown_words(sample_tokenizer):
    result = texts_to_padded_sequences(["supercalifragilistic"], sample_tokenizer)
    assert result.shape == (1, MAX_LEN)

# ── padding tests ────────────────────────────────────────

def test_padding_produces_correct_shape(sample_tokenizer):
    texts  = ["good", "this is amazing", "bad product"]
    result = texts_to_padded_sequences(texts, sample_tokenizer)
    assert result.shape == (3, MAX_LEN)

def test_padding_pads_short_sequences(sample_tokenizer):
    result = texts_to_padded_sequences(["ok"], sample_tokenizer)
    assert (result[0] == 0).sum() > 0

def test_padding_truncates_long_sequences(sample_tokenizer):
    long_text = " ".join(["word"] * 200)
    result    = texts_to_padded_sequences([long_text], sample_tokenizer)
    assert result.shape[1] == MAX_LEN

# ── label encoding tests ─────────────────────────────────

def test_encode_labels_correct_mapping():
    labels = ['negative', 'neutral', 'positive']
    result = encode_labels(labels)
    assert result == [0, 1, 2]

def test_encode_labels_returns_list():
    result = encode_labels(['positive'])
    assert isinstance(result, list)

def test_encode_labels_unknown_raises_error():
    with pytest.raises(KeyError):
        encode_labels(['unknown_label'])
