import pytest
import numpy as np
from unittest.mock import MagicMock
import sys
sys.path.append('../src')
from predict import predict, LABELS


@pytest.fixture
def sample_tokenizer():
    from preprocess import build_tokenizer
    return build_tokenizer(["this product is great", "terrible product"])

@pytest.fixture
def mock_model():
    model = MagicMock()
    model.predict.return_value = np.array([[0.05, 0.05, 0.90]])
    return model


def test_predict_returns_label(mock_model, sample_tokenizer):
    result = predict("great product", mock_model, sample_tokenizer)
    assert result['label'] in ['Negative', 'Neutral', 'Positive']

def test_predict_returns_confidence(mock_model, sample_tokenizer):
    result = predict("great product", mock_model, sample_tokenizer)
    assert 'confidence' in result
    assert '%' in result['confidence']

def test_predict_positive_class(mock_model, sample_tokenizer):
    result = predict("amazing!", mock_model, sample_tokenizer)
    assert result['label'] == 'Positive'

def test_predict_handles_empty_string(mock_model, sample_tokenizer):
    result = predict("", mock_model, sample_tokenizer)
    assert 'label' in result

def test_predict_returns_all_probs(mock_model, sample_tokenizer):
    result = predict("good", mock_model, sample_tokenizer)
    assert set(result['all_probs'].keys()) == {'Negative', 'Neutral', 'Positive'}
