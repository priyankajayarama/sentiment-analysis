import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from preprocess import clean_text, build_tokenizer, texts_to_padded_sequences, encode_labels
from model import build_model


def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'],     label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history.history['loss'],     label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('../docs/training_history.png', dpi=150)
    plt.show()
    print("Saved docs/training_history.png")


def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=['Negative', 'Neutral', 'Positive'],
                yticklabels=['Negative', 'Neutral', 'Positive'],
                cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('../docs/confusion_matrix.png', dpi=150)
    plt.show()
    print("Saved docs/confusion_matrix.png")


def train():
    print("=" * 50)
    print("STEP 1: Loading data...")
    df = pd.read_csv('../data/reviews.csv')
    print(f"  Loaded {len(df)} rows")

    print("\nSTEP 2: Cleaning text...")
    df['review'] = df['review'].apply(clean_text)

    print("\nSTEP 3: Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['review'], df['sentiment'],
        test_size=0.2, random_state=42, stratify=df['sentiment']
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    print("\nSTEP 4: Tokenizing...")
    tokenizer = build_tokenizer(X_train)
    print(f"  Vocabulary size: {len(tokenizer.word_index)}")

    X_train_seq = texts_to_padded_sequences(X_train, tokenizer)
    X_test_seq  = texts_to_padded_sequences(X_test,  tokenizer)
    y_train_enc = np.array(encode_labels(y_train))
    y_test_enc  = np.array(encode_labels(y_test))

    print(f"  X_train shape: {X_train_seq.shape}")

    print("\nSTEP 5: Handling class imbalance...")
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_enc),
        y=y_train_enc
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"  Class weights: {class_weight_dict}")

    print("\nSTEP 6: Building model...")
    model = build_model()
    model.summary()

    print("\nSTEP 7: Training...")
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint('best_model.h5', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        X_train_seq, y_train_enc,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )

    print("\nSTEP 8: Evaluating...")
    y_pred_probs = model.predict(X_test_seq)
    y_pred       = np.argmax(y_pred_probs, axis=1)

    print("\n--- Classification Report ---")
    print(classification_report(y_test_enc, y_pred,
          target_names=['Negative', 'Neutral', 'Positive']))

    print("\nSTEP 9: Saving artifacts...")
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("  tokenizer.pkl saved")
    print("  best_model.h5 saved")

    print("\nSTEP 10: Generating charts...")
    plot_training_history(history)
    plot_confusion_matrix(y_test_enc, y_pred)

    print("\n" + "=" * 50)
    print("TRAINING COMPLETE!")


if __name__ == '__main__':
    train()
