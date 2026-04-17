import pytest
import numpy as np
import sys
sys.path.append('../src')
from model import build_model


@pytest.fixture
def model():
    return build_model()


def test_model_builds_without_error(model):
    assert model is not None

def test_model_output_shape(model):
    dummy_input = np.zeros((4, 100))
    output = model.predict(dummy_input, verbose=0)
    assert output.shape == (4, 3)

def test_model_output_is_probability(model):
    dummy_input = np.zeros((1, 100))
    output = model.predict(dummy_input, verbose=0)
    assert abs(output[0].sum() - 1.0) < 1e-5

def test_model_output_no_negatives(model):
    dummy_input = np.zeros((2, 100))
    output = model.predict(dummy_input, verbose=0)
    assert (output >= 0).all()

def test_model_has_correct_layers(model):
    layer_names = [layer.__class__.__name__ for layer in model.layers]
    assert 'Embedding'     in layer_names
    assert 'Bidirectional' in layer_names
    assert 'Dense'         in layer_names
    assert 'Dropout'       in layer_names
