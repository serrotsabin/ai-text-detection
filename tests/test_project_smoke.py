"""Reproducible smoke tests for the AI-text-detection project.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import (
    calculate_binary_metrics,
    select_threshold_by_macro_f1,
)
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP
from src.models.recurrent_classifier import RecurrentTextClassifier


def available_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class MetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y_true = [0, 0, 0, 1, 1, 1]
        self.y_probability = [0.1, 0.4, 0.8, 0.2, 0.7, 0.9]

    def test_hand_calculated_metrics(self) -> None:
        metrics = calculate_binary_metrics(
            self.y_true, self.y_probability, threshold=0.5
        )
        self.assertEqual(metrics["true_human"], 2)
        self.assertEqual(metrics["human_predicted_as_ai"], 1)
        self.assertEqual(metrics["ai_predicted_as_human"], 1)
        self.assertEqual(metrics["true_ai"], 2)
        self.assertTrue(isclose(metrics["human_recall"], 2 / 3))
        self.assertTrue(isclose(metrics["ai_recall"], 2 / 3))
        self.assertTrue(isclose(metrics["macro_f1"], 2 / 3))
        self.assertTrue(isclose(metrics["auroc"], 2 / 3))

    def test_validation_threshold_selection(self) -> None:
        threshold, score = select_threshold_by_macro_f1(
            self.y_true, self.y_probability
        )
        self.assertEqual(threshold, 0.5)
        self.assertTrue(isclose(score, 2 / 3))


class EvaluatorTests(unittest.TestCase):
    def test_evaluation_artifacts_are_created(self) -> None:
        metadata = pd.DataFrame(
            {
                "sample_id": [f"sample_{index}" for index in range(6)],
                "question_id": [f"question_{index}" for index in range(6)],
                "domain": ["test_domain"] * 6,
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            result = evaluate_and_save(
                y_true=[0, 0, 0, 1, 1, 1],
                ai_probabilities=[0.1, 0.4, 0.8, 0.2, 0.7, 0.9],
                metadata=metadata,
                output_dir=output_directory,
                model_name="dummy_model",
                dataset_name="dummy_dataset",
                split_name="test",
                threshold=0.5,
                seed=42,
                training_seconds=1.25,
                inference_seconds=0.10,
                parameter_count=10,
            )

            self.assertEqual(result["true_human"], 2)
            self.assertEqual(result["true_ai"], 2)
            self.assertTrue((output_directory / "metrics.json").exists())
            self.assertTrue((output_directory / "predictions.parquet").exists())
            self.assertTrue((output_directory / "confusion_matrix.png").exists())

            with (output_directory / "metrics.json").open(
                "r", encoding="utf-8"
            ) as file:
                saved_metrics = json.load(file)
            self.assertEqual(saved_metrics["model_name"], "dummy_model")


class ModelSmokeTests(unittest.TestCase):
    def test_bilstm_forward_and_backward(self) -> None:
        device = available_device()
        model = RecurrentTextClassifier(
            vocabulary_size=30_000,
            embedding_dim=128,
            hidden_dim=64,
            cell_type="lstm",
            bidirectional=True,
            dropout=0.5,
        ).to(device)
        input_ids = torch.randint(1, 30_000, (4, 40), device=device)
        lengths = torch.tensor([40, 30, 20, 10], device=device)
        output = model(input_ids, lengths)
        self.assertEqual(tuple(output.shape), (4,))
        output.sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)

    def test_vanilla_rnn_forward_and_backward(self) -> None:
        device = available_device()
        model = RecurrentTextClassifier(
            vocabulary_size=30_000,
            embedding_dim=128,
            hidden_dim=64,
            cell_type="rnn",
            bidirectional=False,
            dropout=0.5,
        ).to(device)
        input_ids = torch.randint(1, 30_000, (4, 40), device=device)
        lengths = torch.tensor([40, 30, 20, 10], device=device)
        output = model(input_ids, lengths)
        self.assertEqual(tuple(output.shape), (4,))
        output.sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)

    def test_tfidf_mlp_forward_and_backward(self) -> None:
        device = available_device()
        model = TfidfMLP(20_000, 128, 0.3).to(device)
        features = torch.randn(4, 20_000, device=device)
        output = model(features)
        self.assertEqual(tuple(output.shape), (4,))
        output.sum().backward()
        self.assertIsNotNone(model.network[0].weight.grad)

    def test_text_cnn_forward_and_backward(self) -> None:
        device = available_device()
        model = TextCNN(
            vocabulary_size=30_000,
            embedding_dim=128,
            filter_count=64,
            kernel_sizes=[3, 4, 5],
            dropout=0.5,
        ).to(device)
        input_ids = torch.randint(1, 30_000, (4, 383), device=device)
        lengths = torch.tensor([383, 250, 100, 20], device=device)
        output = model(input_ids, lengths)
        self.assertEqual(tuple(output.shape), (4,))
        output.sum().backward()
        self.assertIsNotNone(model.embedding.weight.grad)


class SequenceAlignmentTests(unittest.TestCase):
    def test_saved_sequences_match_frozen_splits(self) -> None:
        sequence_directory = Path("data/processed/sequences")
        required_paths = [
            sequence_directory / f"hc3_{split}_sequences.npz"
            for split in ("train", "validation", "test")
        ]
        required_paths.extend(
            Path(f"data/processed/hc3_{split}.parquet")
            for split in ("train", "validation", "test")
        )
        if not all(path.exists() for path in required_paths):
            self.skipTest("Processed HC3 sequence files are not available.")

        for split in ("train", "validation", "test"):
            sequence_path = sequence_directory / f"hc3_{split}_sequences.npz"
            metadata_path = Path(f"data/processed/hc3_{split}.parquet")
            with np.load(sequence_path, allow_pickle=False) as sequence_data:
                sample_ids = sequence_data["sample_ids"]
                labels = sequence_data["labels"]
                input_ids = sequence_data["input_ids"]
                lengths = sequence_data["lengths"]
            metadata = pd.read_parquet(metadata_path)

            self.assertEqual(input_ids.shape[0], len(metadata))
            self.assertEqual(lengths.shape, (len(metadata),))
            self.assertTrue(
                np.array_equal(
                    sample_ids, metadata["sample_id"].astype(str).to_numpy()
                )
            )
            self.assertTrue(np.array_equal(labels, metadata["label"].to_numpy()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
