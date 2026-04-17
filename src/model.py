from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dense, Dropout
)

def build_model(vocab_size=10000, embedding_dim=64, max_len=100):
    """
    Builds the Bidirectional LSTM model.

    Architecture:
    Embedding → BiLSTM(64) → Dropout → BiLSTM(32) → Dropout → Dense(24) → Dense(3)
    """
    model = Sequential([
        Embedding(input_dim=vocab_size + 1,
                  output_dim=embedding_dim,
                  input_length=max_len),

        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.5),

        Bidirectional(LSTM(32)),
        Dropout(0.3),

        Dense(24, activation='relu'),
        Dense(3,  activation='softmax')
    ])

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model
