"""Print test metrics for both models. Run with python evaluate_models.py."""

from sklearn.metrics import classification_report

import ml_models as ml


def evaluate_model(name, texts, labels, vectorizer, classifier):
    """Compare predictions with the human labels in a test split."""
    # Reuse the trained vocabulary without fitting on the test messages.
    features = vectorizer.transform(texts)
    predictions = classifier.predict(features)
    print(f"\n{name} - {len(texts)} test messages")
    print(classification_report(
        labels, predictions, digits=4, zero_division=0
    ))


def main():
    texts, labels = ml.load_emotion_data(ml.GOEMOTIONS / "test.tsv")
    evaluate_model(
        "Emotion classifier", texts, labels, ml._emotion_vectorizer, ml._emotion_clf
    )

    texts, labels = ml.load_conflict_data(ml.OFFENSIVE / "test_text.txt")
    evaluate_model(
        "Offensive language classifier", texts, labels,
        ml._conflict_vectorizer, ml._conflict_clf
    )


if __name__ == "__main__":
    main()
