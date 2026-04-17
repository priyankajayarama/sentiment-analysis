import pickle
import numpy as np
from tensorflow.keras.models import load_model
from preprocess import clean_text, texts_to_padded_sequences

LABELS = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}


def load_artifacts(model_path='best_model.h5', tokenizer_path='tokenizer.pkl'):
    model = load_model(model_path)
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict(text: str, model, tokenizer):
    cleaned  = clean_text(text)
    sequence = texts_to_padded_sequences([cleaned], tokenizer)
    probs    = model.predict(sequence, verbose=0)[0]

    predicted_class = np.argmax(probs)
    confidence      = probs[predicted_class]

    return {
        'label':      LABELS[predicted_class],
        'confidence': f'{confidence:.0%}',
        'all_probs':  {LABELS[i]: f'{p:.0%}' for i, p in enumerate(probs)}
    }


if __name__ == '__main__':
    model, tokenizer = load_artifacts()
    tests = [
        "This product is absolutely amazing!",
        "Worst thing I have ever bought.",
        "It is okay, nothing special."
    ]
    for text in tests:
        result = predict(text, model, tokenizer)
        print(f"\n'{text}'\n  -> {result['label']} ({result['confidence']})")
        print(f"     All probs: {result['all_probs']}")
