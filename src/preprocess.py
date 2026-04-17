import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---- Constants ----
MAX_WORDS = 10000
MAX_LEN   = 100

def clean_text(text):
    """Remove noise from raw text."""
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)         # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)     # remove punctuation/numbers
    text = text.strip()
    return text

def build_tokenizer(texts):
    """Learns vocabulary from training texts only."""
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
    tokenizer.fit_on_texts(texts)
    return tokenizer

def texts_to_padded_sequences(texts, tokenizer):
    """Converts sentences into a 2D padded matrix."""
    sequences = tokenizer.texts_to_sequences(texts)
    padded    = pad_sequences(sequences, maxlen=MAX_LEN,
                              padding='post', truncating='post')
    return padded

# ---- Label encoding ----
LABEL_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}

def encode_labels(labels):
    return [LABEL_MAP[l] for l in labels]
