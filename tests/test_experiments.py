"""Tests for the follow-up experiment code (held-out domain, augmentation, broader MAGE)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import prepare_mage_broader as pmb
from src.experiments.augmentation import augment_frame, perturb_test, transform
from src.experiments.detectors import binary_metrics, load_scorer_dir, train_detector
from src.experiments.heldout_domain import fold_frames


def toy(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    human = ["i think it is pretty much what you said , basically ok", "yeah my car does nt start in winter lol",
             "it depends , most people just get it from the store"]
    ai = ["There are several factors to consider, including the cost and the benefits.",
          "It is important to note that this process can vary depending on the situation.",
          "Overall, the main reason is that it helps to improve efficiency and reduce costs."]
    rows = []
    for i in range(n):
        lab = int(i % 3 == 0)
        base = (ai if lab else human)[rng.integers(3)]
        rows.append({"sample_id": f"s{i}", "question_id": f"q{i}", "domain": ["finance", "medicine", "reddit_eli5"][i % 3],
                     "text": f"{base} variant {i} word{i % 7}", "label": lab, "split": "train"})
    return pd.DataFrame(rows)


class AugmentationTests(unittest.TestCase):
    def test_transformations(self) -> None:
        self.assertEqual(transform("a , b .", "spacing", "x", 1), "a, b.")
        self.assertEqual(transform("Hello, world!", "punctuation", "x", 1), "Hello world")
        self.assertEqual(transform("Hello", "uppercase", "x", 1), "HELLO")
        t1 = transform("understanding mechanisms requires patience", "typo", "id1", 7)
        self.assertEqual(t1, transform("understanding mechanisms requires patience", "typo", "id1", 7))  # deterministic
        self.assertNotEqual(t1, "understanding mechanisms requires patience")

    def test_augment_frame_keeps_groups_and_labels(self) -> None:
        f = toy()
        a = augment_frame(f)
        self.assertGreater(len(a), len(f))
        self.assertEqual(set(a.question_id), set(f.question_id))
        orig = f.set_index("sample_id").label
        aug = a[a.augmentation != "none"]
        self.assertTrue(all(orig[s.split("__aug_")[0]] == l for s, l in zip(aug.sample_id, aug.label)))
        self.assertFalse(aug.text.isin(set(f.text)).any())

    def test_perturb_test_uses_test_seed(self) -> None:
        f = toy(9)
        self.assertEqual(list(perturb_test(f, "typo").text), list(perturb_test(f, "typo").text))


class DetectorTests(unittest.TestCase):
    def test_train_save_load_roundtrip(self) -> None:
        tr, va = toy(150, 0), toy(60, 1)
        for kind in ["surface", "tfidf_lr", "text_cnn", "tfidf_mlp"]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                s = train_detector(kind, tr, va, torch.device("cpu"), max_epochs=1)
                p = s.predict(va)
                self.assertEqual(p.shape, (len(va),))
                self.assertTrue(np.all((p >= 0) & (p <= 1)))
                s.save(Path(d))
                p2 = load_scorer_dir(kind, Path(d), torch.device("cpu")).predict(va)
                np.testing.assert_allclose(p, p2, atol=1e-5)

    def test_binary_metrics_counts(self) -> None:
        m = binary_metrics([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8], 0.5)
        self.assertEqual((m["human_predicted_as_ai"], m["ai_predicted_as_human"], m["errors"]), (1, 1, 2))


class HeldOutDomainTests(unittest.TestCase):
    def test_fold_has_no_target_domain_in_training(self) -> None:
        hc3 = {"train": toy(90, 0).assign(split="train"), "validation": toy(30, 1).assign(split="validation"),
               "test": toy(30, 2).assign(split="test")}
        hc3["validation"]["question_id"] = "v" + hc3["validation"]["question_id"]
        hc3["validation"]["text"] = "v " + hc3["validation"]["text"]
        hc3["test"]["question_id"] = "t" + hc3["test"]["question_id"]
        hc3["test"]["text"] = "t " + hc3["test"]["text"]
        tr, va, tt, ta, st = fold_frames(hc3, "medicine")
        self.assertFalse((tr.domain == "medicine").any() or (va.domain == "medicine").any())
        self.assertTrue((tt.domain == "medicine").all() and (ta.domain == "medicine").all())
        self.assertFalse((st.domain == "medicine").any())


class MageBroaderTests(unittest.TestCase):
    def test_src_parsing(self) -> None:
        self.assertEqual(pmb.parse_src("cmv_human"), ("cmv", "human", "Human"))
        self.assertEqual(pmb.parse_src("sci_gen_machine_topical_flan_t5_xxl")[::2], ("sci_gen", "FLAN-T5"))
        self.assertEqual(pmb.parse_src("wp_machine_continuation_bloom_7b")[2], "BigScience")
        self.assertEqual(pmb.parse_src("eli5_machine_continuation_7B")[2], "LLaMA")

    def test_prepare_inverts_labels_and_removes_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            raw, out = Path(d) / "raw", Path(d) / "out"
            raw.mkdir(); out.mkdir()
            pd.DataFrame({"text": ["human text one", "machine text two", "machine text two", "in hc3 already", ""],
                          "label": [1, 0, 0, 1, 1],
                          "src": ["cmv_human", "cmv_machine_specified_gpt_j", "cmv_machine_specified_gpt_j", "eli5_human", "cmv_human"]}
                         ).to_csv(raw / "test.csv", index=False)
            old = (pmb.RAW_DIR, pmb.OUT_DIR)
            pmb.RAW_DIR, pmb.OUT_DIR = raw, out
            try:
                audit = pmb.prepare("main_test", {"in hc3 already"})
            finally:
                pmb.RAW_DIR, pmb.OUT_DIR = old
            res = pd.read_parquet(out / "mage_main_test.parquet")
            self.assertEqual(audit["exact_duplicates_removed"], 1)
            self.assertEqual(audit["hc3_overlap_removed"], 1)
            self.assertEqual(dict(zip(res.text, res.label)), {"human text one": 0, "machine text two": 1})
            self.assertEqual(set(res.generator_family), {"Human", "EleutherAI"})


if __name__ == "__main__":
    unittest.main()
