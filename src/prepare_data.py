"""
Data preparation script.
Option A: Download IMDB dataset via TensorFlow (recommended)
Option B: Generate synthetic reviews from supermarket_sales.csv
"""
import pandas as pd
import numpy as np


def prepare_from_supermarket(filepath='../data/supermarket_sales.csv'):
    """Generate labelled reviews from supermarket sales CSV."""
    df = pd.read_csv(filepath)
    print("Columns:", df.columns.tolist())

    def rating_to_label(rating):
        if rating <= 3:   return 'negative'
        elif rating <= 6: return 'neutral'
        else:             return 'positive'

    def rating_to_review(row):
        product = row.get('Product line', 'the product')
        label   = rating_to_label(row.get('Rating', 5))
        templates = {
            'negative': [
                f"Very disappointed with {product}. Would not recommend.",
                f"Terrible experience. Poor quality product. Waste of money.",
                f"Expected much better from {product}. Very unsatisfied."
            ],
            'neutral': [
                f"Decent {product}. Nothing special about it.",
                f"Average purchase. Met basic expectations.",
                f"It is okay. Could be better, could be worse."
            ],
            'positive': [
                f"Excellent {product}! Very happy with my purchase.",
                f"Great quality. Highly recommend to everyone!",
                f"Amazing experience with {product}. Will buy again!"
            ]
        }
        review = np.random.choice(templates[label])
        return review, label

    results = df.apply(rating_to_review, axis=1, result_type='expand')
    results.columns = ['review', 'sentiment']

    print(results['sentiment'].value_counts())
    results.to_csv('../data/reviews.csv', index=False)
    print("Saved to data/reviews.csv")
    return results


def validate_dataset(filepath='../data/reviews.csv'):
    df = pd.read_csv(filepath)
    print("\n=== DATASET VALIDATION ===")
    print(f"Total rows:    {len(df)}")
    print(f"Columns:       {df.columns.tolist()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nLabel distribution:\n{df['sentiment'].value_counts()}")
    print(f"\nSample reviews:")
    print(df.sample(3)[['review', 'sentiment']].to_string())

    counts           = df['sentiment'].value_counts()
    imbalance_ratio  = counts.max() / counts.min()
    if imbalance_ratio > 2:
        print(f"\nWARNING: Class imbalance detected (ratio: {imbalance_ratio:.1f}x)")
    else:
        print(f"\nClasses are balanced (ratio: {imbalance_ratio:.1f}x)")


if __name__ == '__main__':
    prepare_from_supermarket()
    validate_dataset()
