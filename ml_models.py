"""Train and cache the two classifiers used by the emotional timeline."""

import csv
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
GOEMOTIONS = ROOT / "datasets" / "goemotions"
OFFENSIVE = ROOT / "datasets" / "offensive"
# Map the eight selected GoEmotions labels to six predictions.
EMOTION_GROUPS = {
    "Anger": "Frustration",
    "Annoyance": "Frustration",
    "Disappointment": "Sadness",
    "Sadness": "Sadness",
    "Caring": "Caring",
    "Disapproval": "Disapproval",
    "Neutral": "Neutral",
    "Remorse": "Remorse",
}
EMOTIONS = set(EMOTION_GROUPS.values())
COMMUNICATION = {"0": "Not offensive", "1": "Offensive"}


def _open_data(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run 'python download_datasets.py' from the project "
            "directory. See README.md under Dataset setup."
        )
    return path.open(encoding="utf-8-sig", newline="")


def _read_lines(path: Path) -> list[str]:
    """Keep blank lines so a message and its label stay on the same line."""
    with _open_data(path) as file:
        return [line.strip() for line in file]


def load_emotion_data(path: Path = GOEMOTIONS / "train.tsv"):
    """Use the same six emotion groups for training, validation and testing."""
    path = Path(path)
    # IDs start at zero and follow the order of the names in emotions.txt.
    names = _read_lines(path.parent / "emotions.txt")
    emotion_by_id = {str(i): name.capitalize() for i, name in enumerate(names)}

    texts = []
    labels = []
    with _open_data(path) as source:
        reader = csv.reader(source, delimiter="\t", strict=True)
        for row in reader:
            if len(row) != 3:
                raise ValueError(f"{path}:{reader.line_num}: expected three TSV fields")

            text, raw_ids, _comment_id = row
            emotion_ids = raw_ids.split(",")
            for emotion_id in emotion_ids:
                if emotion_id not in emotion_by_id:
                    raise ValueError(f"{path}:{reader.line_num}: unknown emotion ID {emotion_id!r}")

            # The classifier predicts one emotion, so skip mixed labels like "2,5".
            text = text.strip()
            if not text or len(emotion_ids) != 1:
                continue
            label = emotion_by_id[emotion_ids[0]]
            if label in EMOTION_GROUPS:
                texts.append(text)
                labels.append(EMOTION_GROUPS[label])
    return texts, labels


def load_conflict_data(path: Path = OFFENSIVE / "train_text.txt"):
    """Pair each TweetEval message with the rating on the same line."""
    path = Path(path)
    split = path.name.removesuffix("_text.txt")
    labels_path = path.parent / f"{split}_labels.txt"
    messages = _read_lines(path)
    ratings = _read_lines(labels_path)
    if len(messages) != len(ratings):
        line = min(len(messages), len(ratings)) + 1
        raise ValueError(f"{path}:{line}: line count differs from {labels_path}")

    texts = []
    labels = []
    for index, message in enumerate(messages):
        rating = ratings[index]
        if rating not in COMMUNICATION:
            raise ValueError(f"{labels_path}:{index + 1}: invalid label {rating!r}")

        # TweetEval replaces usernames and links with these two placeholders.
        words = [word for word in message.split() if word not in ("@user", "URL")]
        if words:
            texts.append(" ".join(words))
            labels.append(COMMUNICATION[rating])
    return texts, labels


def _load_or_train_model(prefix, load_data, expected_labels, ngram_range):
    """Load both saved files, or train a new pair using the given data loader."""
    vectorizer_path = MODEL_DIR / f"{prefix}_vectorizer.pkl"
    classifier_path = MODEL_DIR / f"{prefix}_classifier.pkl"
    if vectorizer_path.is_file() and classifier_path.is_file():
        with vectorizer_path.open("rb") as file:
            vectorizer = pickle.load(file)
        with classifier_path.open("rb") as file:
            classifier = pickle.load(file)
        return vectorizer, classifier

    texts, labels = load_data()
    if set(labels) != expected_labels:
        raise ValueError(
            f"{prefix}: expected training labels {sorted(expected_labels)}, got {sorted(set(labels))}"
        )

    # Shared character patterns help match variations such as "sorry" and "sorryyyy".
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        min_df=3,
        sublinear_tf=True,
    )
    features = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(C=4, max_iter=1000)
    classifier.fit(features, labels)

    MODEL_DIR.mkdir(exist_ok=True)
    with vectorizer_path.open("wb") as file:
        pickle.dump(vectorizer, file)
    with classifier_path.open("wb") as file:
        pickle.dump(classifier, file)
    return vectorizer, classifier


# Each classifier needs the same vocabulary it used during training.
_emotion_vectorizer, _emotion_clf = _load_or_train_model(
    "goemotions_6_v1", load_emotion_data, EMOTIONS, ngram_range=(2, 5)
)
_conflict_vectorizer, _conflict_clf = _load_or_train_model(
    "tweeteval_offensive_v2", load_conflict_data, set(COMMUNICATION.values()), ngram_range=(3, 5)
)


def predict_emotion(text: str, vectorizer=_emotion_vectorizer, clf=_emotion_clf) -> str:
    """Estimate the emotion expressed in one message."""
    features = vectorizer.transform([text])
    return str(clf.predict(features)[0])


def predict_conflict(text: str, vectorizer=_conflict_vectorizer, clf=_conflict_clf) -> str:
    """Flag potentially offensive wording in one message."""
    features = vectorizer.transform([text])
    return str(clf.predict(features)[0])
