"""Run from the project root after python download_datasets.py."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import ml_models as ml


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "emotions.txt").write_text(
            "anger\njoy\nneutral\nannoyance\ndisappointment\nsadness\n", encoding="utf-8"
        )

    def test_emotions_keep_only_selected_single_labels(self):
        path = self.root / "sample.tsv"
        path.write_text(
            "  angry  \t0\ta\nmixed\t0,3\tb\nhappy\t1\tc\n  \t0\td\nok\t2\te\n"
            "annoyed\t3\tf\nlet down\t4\tg\nsad\t5\th\n",
            encoding="utf-8",
        )
        texts, labels = ml.load_emotion_data(path)
        self.assertEqual(texts, ["angry", "ok", "annoyed", "let down", "sad"])
        self.assertEqual(labels, ["Frustration", "Neutral", "Frustration", "Sadness", "Sadness"])

    def test_offensive_labels_stay_aligned_after_removing_placeholders(self):
        path = self.root / "sample_text.txt"
        path.write_text("@user Thanks, friend URL\n@user URL\n rude \n", encoding="utf-8")
        (self.root / "sample_labels.txt").write_text("0\n0\n1\n", encoding="utf-8")
        self.assertEqual(
            ml.load_conflict_data(path), (["Thanks, friend", "rude"], ["Not offensive", "Offensive"])
        )

    def test_malformed_emotion_rows_report_source(self):
        for data in ["bad\t0", "bad\t0,99\tid"]:
            with self.subTest(data=data):
                path = self.root / "broken"
                path.write_text(data, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "broken:1:"):
                    ml.load_emotion_data(path)

    def test_invalid_or_misaligned_labels_report_source(self):
        path = self.root / "val_text.txt"
        path.write_text("hi\nthere\n", encoding="utf-8")
        cases = [
            ("1\n2", "val_labels.txt:2"),
            ("1", "val_text.txt:2"),
            ("1\n0\n1", "val_text.txt:3"),
        ]
        for labels, error in cases:
            with self.subTest(labels=labels):
                (self.root / "val_labels.txt").write_text(labels, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    ml.load_conflict_data(path)

    def test_missing_data_explains_setup(self):
        with self.assertRaisesRegex(FileNotFoundError, "download_datasets.py"):
            ml.load_conflict_data(self.root / "missing_text.txt")

    def test_incomplete_training_labels_do_not_create_cache(self):
        with patch.object(ml, "MODEL_DIR", self.root):
            with self.assertRaisesRegex(ValueError, "expected training labels"):
                loader = Mock(return_value=(["hi"], ["A"]))
                ml._load_or_train_model("sample", loader, {"A", "B"}, ngram_range=(2, 5))
            self.assertFalse(list(self.root.glob("*.pkl")))

    def test_versioned_cache_reuses_complete_pairs_only(self):
        loader = Mock(return_value=(["yes"] * 3 + ["no"] * 3, ["A"] * 3 + ["B"] * 3))
        for part in ("classifier", "vectorizer"):
            (self.root / f"sample_v1_{part}.pkl").write_bytes(b"old version")

        def predict():
            vectorizer, classifier = ml._load_or_train_model(
                "sample_v2", loader, {"A", "B"}, ngram_range=(2, 5)
            )
            return ml.predict_emotion("yes", vectorizer, classifier)

        with patch.object(ml, "MODEL_DIR", self.root):
            self.assertEqual(predict(), "A")  # First run trains the model.
            self.assertEqual(predict(), "A")  # Second run uses the saved pair.
            loader.assert_called_once()
            (self.root / "sample_v2_classifier.pkl").unlink()
            self.assertEqual(predict(), "A")
            self.assertEqual(loader.call_count, 2)


class IntegrationTests(unittest.TestCase):
    def test_both_models_recognize_shared_word_fragments(self):
        for vectorizer, classifier in [
            (ml._emotion_vectorizer, ml._emotion_clf),
            (ml._conflict_vectorizer, ml._conflict_clf),
        ]:
            features = vectorizer.transform(["sorry", "sorryyyy"])
            self.assertGreater(features[0].multiply(features[1]).nnz, 0)
            self.assertEqual(features.shape[1], classifier.n_features_in_)

    def test_training_splits_and_models(self):
        emotion_counts = {
            "Frustration": 2476, "Caring": 649, "Disapproval": 1402,
            "Neutral": 12823, "Remorse": 353, "Sadness": 1526,
        }
        for loader, classifier, counts in [
            (ml.load_emotion_data, ml._emotion_clf, emotion_counts),
            (ml.load_conflict_data, ml._conflict_clf, {"Not offensive": 7975, "Offensive": 3941}),
        ]:
            texts, labels = loader()
            self.assertEqual(len(texts), len(labels))
            self.assertEqual(Counter(labels), counts)
            self.assertEqual(set(classifier.classes_), set(counts))

    def test_timeline_skips_empty_messages(self):
        from tools import analyze_emotional_timeline

        result = analyze_emotional_timeline.run(
            conversation="User: You never listen.\n\nOther:  \nOther: I'm sorry."
        )
        lines = result.splitlines()
        self.assertEqual(len(lines), 2)
        for line, speaker in zip(lines, ["User", "Other"]):
            self.assertTrue(line.startswith(f"[{speaker}]"))
            emotion, communication = line.split("Emotion: ")[1].split(" | Communication: ")
            self.assertIn(emotion, ml.EMOTIONS)
            self.assertIn(communication, ml.COMMUNICATION.values())
