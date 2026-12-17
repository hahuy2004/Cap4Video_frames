import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from eval_retrieval import calculate_similarities, evaluate
from igsa import Aggregator, aggregate_branch, load_query_variants
from train import get_args


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[[.9, .1, .4], [.3, .7, .2]],
                                [[.2, .8, .5], [.9, .4, .3]],
                                [[.4, .3, .9], [.8, .2, .6]]])

    def test_rrf_uses_harmonic_not_fixed_weights(self):
        expected = np.zeros((2, 3))
        for weight, matrix in zip([1, .5, .25], self.scores):
            ranks = np.argsort(np.argsort(-matrix, axis=1), axis=1)
            expected += weight / (ranks + 2)
        np.testing.assert_allclose(Aggregator(1).aggregate(self.scores), expected)

    def test_mean_max_and_voting(self):
        np.testing.assert_allclose(Aggregator(2).aggregate(self.scores), self.scores.mean(0))
        np.testing.assert_allclose(Aggregator(4).aggregate(self.scores), self.scores.max(0))
        votes = np.array([[1, 1, 1], [2, 1, 0]])
        np.testing.assert_allclose(Aggregator(3).aggregate(self.scores),
                                   votes + 1e-4 * self.scores[0])

    def test_query_major_reshape(self):
        stacked = np.arange(27).reshape(3, 3, 3)
        flattened = stacked.transpose(1, 0, 2).reshape(9, 3)
        for strategy in range(1, 5):
            np.testing.assert_allclose(aggregate_branch(flattened, 3, 3, strategy),
                                       Aggregator(strategy).aggregate(stacked))

    def test_baseline_bypasses_rank_aggregation(self):
        original = np.array([[.9, .2], [.3, .7]])
        for strategy in range(1, 5):
            np.testing.assert_array_equal(aggregate_branch(original, 2, 1, strategy), original)

    def test_bad_scores_fail(self):
        with self.assertRaises(ValueError):
            aggregate_branch(np.ones((6, 3)), 3, 3, 1)
        with self.assertRaises(ValueError):
            Aggregator(1).aggregate(np.full((3, 2, 2), np.nan))
        with self.assertRaises(ValueError):
            Aggregator(5)


class QueryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "augmentation.json"
        self.data = {"video2": {"gt": "query two", "titles": ["aux"]},
                     "video1": {"gt": "query one", "titles": ["aux"]}}

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8-sig")
        return str(self.path)

    def test_baseline_order(self):
        ids, queries = load_query_variants(self.data)
        self.assertEqual(ids, ["video2", "video1"])
        self.assertEqual(queries, [["query two"], ["query one"]])

    def test_exact_caption_selection_and_budget(self):
        path = self.write({
            "video2": {"cap_1": {"original": "wrong query", "augment": ["wrong"]},
                       "cap_2": {"original": "query two", "augment": ["a", "b", "c"]}},
            "video1": ["d", "e", "f"]})
        _, queries = load_query_variants(self.data, path, 2)
        self.assertEqual(queries, [["query two", "a", "b"], ["query one", "d", "e"]])

    def test_missing_wrong_short_empty_and_ambiguous_fail(self):
        bad_entries = [
            None,
            {"cap_1": {"original": "another query", "augment": ["a", "b"]}},
            ["only one"],
            ["a", ""],
            {"cap_1": {"original": "query two", "augment": ["a", "b"]},
             "cap_2": {"original": "query two", "augment": ["c", "d"]}},
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry):
                path = self.write({"video2": entry, "video1": ["a", "b"]})
                with self.assertRaises(ValueError):
                    load_query_variants(self.data, path, 2)
        with self.assertRaises(ValueError):
            load_query_variants(self.data, str(self.path), 0)
        with self.assertRaises(FileNotFoundError):
            load_query_variants(self.data, str(self.path) + ".missing", 2)

    def test_real_loader_keeps_gallery_and_titles_unaugmented(self):
        from dataloaders.dataloader_msrvtt_retrieval import MSRVTT_DataLoader

        class Tokenizer:
            def tokenize(self, text):
                return text.split()

            def convert_tokens_to_ids(self, words):
                return list(range(1, len(words) + 1))

        data_path = Path(self.temp.name) / "eval.json"
        data_path.write_text(json.dumps(self.data), encoding="utf-8")
        path = self.write({"video2": ["a", "b"], "video1": ["c", "d"]})
        loader = MSRVTT_DataLoader(str(data_path), "unused", Tokenizer(), max_words=8,
                                   load_video=False, aug_json_path=path, fqs_k=2)
        sample = loader[0]
        self.assertEqual(len(loader), 2)
        self.assertEqual(sample[0].shape, (3, 8))
        self.assertEqual(sample[5].shape, (1, 8))
        loader.load_video = True
        with patch.object(loader, "_get_rawframes", return_value=(1, 1)) as frames:
            loader[0]
            frames.assert_called_once_with(["video2"])


class ScoringTests(unittest.TestCase):
    """Exercise feature caching with an uneven final batch, without real weights."""

    def run_scoring(self, variants, video_branch):
        class Model:
            loose_type = True
            gallery_encoded = 0

            def get_text_output(self, ids):
                if ids.shape[1] == 1:  # query: [B*variants, 1, words]
                    return ids[:, 0].float().unsqueeze(-1)
                return ids.float().unsqueeze(-1)

            def get_video_output(self, video):
                self.gallery_encoded += len(video)
                return video.float()

            def get_text_video_title_output(self, ids, video, titles, train_video, **kwargs):
                return (self.get_text_output(ids),
                        self.get_video_output(video) if train_video else torch.tensor([1]),
                        self.get_text_output(titles))

            def similarity(self, text, visual, titles, mask, video_mask, title_mask, **kwargs):
                assert text.ndim == 3
                assert mask.shape[1] == 1
                gallery = visual[:, 0] if video_branch else titles[:, 0, 0, 0]
                return text[:, 0, 0, None] * 100 + gallery[None, :]

            get_video_text_similarity_logits = similarity
            get_titles_similarity_logits = similarity

        n = 3
        ids = torch.arange(n * variants).reshape(n, variants, 1)
        gallery = torch.arange(n).reshape(n, 1)
        titles = gallery.reshape(n, 1, 1).expand(n, 2, 1)
        dataset = TensorDataset(ids, torch.ones_like(ids), torch.zeros_like(ids),
                                gallery, torch.ones(n, 1, dtype=torch.long),
                                titles, torch.ones_like(titles))
        model = Model()
        scores = calculate_similarities(model, DataLoader(dataset, batch_size=2),
                                        torch.device("cpu"), video_branch)
        expected = np.arange(n * variants)[:, None] * 100 + np.arange(n)[None, :]
        np.testing.assert_array_equal(scores, expected)
        self.assertEqual(model.gallery_encoded, n if video_branch else 0)

    def test_both_branches_baseline_and_seven_variants(self):
        for variants in (1, 7):
            for video_branch in (False, True):
                with self.subTest(variants=variants, video_branch=video_branch):
                    self.run_scoring(variants, video_branch)


class CommandLineTests(unittest.TestCase):
    def test_flags_and_baseline(self):
        args = get_args(argv=["--do_eval", "--output_dir", "unused"])
        self.assertIsNone(args.aug_json_path)
        args = get_args(argv=["--do_eval", "--output_dir", "unused", "--aug_json_path", "aug.json",
                              "--fqs_k", "6", "--aggregation_strategy", "1"])
        self.assertEqual(args.fqs_k, 6)

    def test_invalid_budget_and_training_fail(self):
        for flags in (["--do_eval", "--fqs_k", "0"], ["--do_train"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                get_args(argv=["--output_dir", "unused", "--aug_json_path", "aug.json"] + flags)


class EvaluationTests(unittest.TestCase):
    def test_full_evaluation_fuses_each_branch_and_writes_actual_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "eval.json"
            augmentation = root / "aug.json"
            video, titles = root / "video.bin", root / "titles.bin"
            annotation.write_text(json.dumps({
                "video0": {"gt": "original zero", "titles": ["caption"]},
                "video1": {"gt": "original one", "titles": ["caption"]}}), encoding="utf-8")
            augmentation.write_text(json.dumps({
                "video0": ["augmented zero"], "video1": ["augmented one"]}), encoding="utf-8")
            video.touch()
            titles.touch()
            raw_video = np.array([[.9, .1], [.1, .9], [.2, .8], [.8, .2]])
            raw_titles = np.array([[.8, .2], [.7, .3], [.1, .9], [.2, .8]])
            args = get_args(argv=[
                "--do_eval", "--output_dir", str(root / "out"),
                "--val_csv", str(annotation), "--video_model", str(video),
                "--titles_model", str(titles), "--aug_json_path", str(augmentation),
                "--fqs_k", "1", "--aggregation_strategy", "1",
                "--sim_header", "seqTransf", "--interaction", "wti"])
            configurations = []

            def load_model(config, path, device):
                configurations.append((config.sim_header, config.interaction))
                return object()

            def scores(model, loader, device, video_branch):
                self.assertEqual(loader.dataset.load_video, video_branch)
                return raw_video if video_branch else raw_titles

            cpu = torch.device("cpu")
            with patch.dict("os.environ", {"WORLD_SIZE": "1"}), \
                    patch("util.get_logger"), \
                    patch("eval_retrieval.torch.cuda.is_available", return_value=True), \
                    patch("eval_retrieval.torch.device", return_value=cpu), \
                    patch("eval_retrieval._load_model", side_effect=load_model), \
                    patch("eval_retrieval.calculate_similarities", side_effect=scores):
                result = evaluate(args)
            self.assertEqual(configurations, [("seqTransf", "wti"), ("meanP", "dp")])
            expected = (.73 * aggregate_branch(raw_video, 2, 2, 1)
                        + .27 * aggregate_branch(raw_titles, 2, 2, 1))
            np.testing.assert_allclose(np.load(root / "out/msrvtt_fusion_matrix.npy"), expected)
            baseline = .73 * raw_video[::2] + .27 * raw_titles[::2]
            np.testing.assert_allclose(np.load(root / "out/msrvtt_original_fusion_matrix.npy"),
                                       baseline)
            document = json.loads((root / "out/metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(document["video_ids"], ["video0", "video1"])
            self.assertEqual(document["metrics"], result)


if __name__ == "__main__":
    unittest.main()
