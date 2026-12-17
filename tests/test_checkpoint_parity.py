import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from checkpoint_utils import (read_state_dict, resolve_checkpoint_config,
                              save_best_checkpoint, write_checkpoint_metadata)
from eval_retrieval import (calculate_similarities, load_weights_strict,
                            select_best_titles, _compare_reference)
from metrics import compute_metrics, compute_metrics_one_rank
from train import get_args


def arguments(*extra):
    return get_args(argv=["--do_eval", "--output_dir", "unused", "--loose_type",
                          "--max_words", "6", "--max_frames", "2"] + list(extra))


class CheckpointTests(unittest.TestCase):
    def test_old_video_recovers_all_four_layers_despite_cli_two(self):
        args = arguments("--cross_num_hidden_layers", "2", "--text_pool_type", "clip_top1")
        state = {"transformerClip.resblocks.{}.attn.in_proj_weight".format(i): torch.zeros(1)
                 for i in range(4)}
        state.update({"text_weight_fc.0.weight": torch.zeros(1),
                      "text_weight_fc.2.weight": torch.zeros(1),
                      "sentence_position_embeddings.weight": torch.zeros(30, 64)})
        config, _ = resolve_checkpoint_config(args, state, "absent.bin", "video", Mock())
        self.assertEqual(config.cross_num_hidden_layers, 4)
        self.assertEqual(config.sim_header, "seqTransf")
        self.assertEqual(config.interaction, "wti")
        self.assertEqual(config.wti_arch, 2)
        self.assertEqual(config.text_pool_type, "transf_avg")
        self.assertEqual(args.cross_num_hidden_layers, 2)

    def test_titles_configuration_independent_of_video(self):
        args = arguments("--sim_header", "seqTransf", "--interaction", "wti",
                         "--cross_num_hidden_layers", "4",
                         "--titles_cross_num_hidden_layers", "2")
        config, _ = resolve_checkpoint_config(args, {}, "absent.bin", "titles", Mock())
        self.assertEqual((config.sim_header, config.interaction), ("meanP", "dp"))
        self.assertEqual(config.cross_num_hidden_layers, 2)

    def test_strict_loading_rejects_missing_unused_and_wrong_shapes(self):
        model = torch.nn.Linear(3, 2)
        original = model.state_dict()
        load_weights_strict(model, original, "good.bin")
        for state in (
            {"weight": original["weight"]},
            dict(original, unused_layer=torch.zeros(1)),
            dict(original, weight=torch.zeros(2, 4)),
        ):
            with self.subTest(keys=list(state)):
                with self.assertRaisesRegex(ValueError, "Checkpoint/config mismatch"):
                    load_weights_strict(model, state, "bad.bin")

    def test_best_weights_and_metadata_round_trip_for_both_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments("--text_pool_type", "transf_avg")
            args.output_dir = directory
            for branch in ("video", "titles"):
                model = torch.nn.Module()
                model.clip = torch.nn.Module()
                model.clip.token_embedding = torch.nn.Embedding(4, 3)
                path = save_best_checkpoint(args, model, branch, epoch=3, score=48.8,
                                             source="pytorch_model.bin.3")
                state = read_state_dict(path)
                torch.testing.assert_close(state["clip.token_embedding.weight"],
                                           model.clip.token_embedding.weight)
                metadata = json.loads(Path(path + ".json").read_text(encoding="utf-8"))
                self.assertEqual(metadata["branch"], branch)
                self.assertEqual(metadata["epoch"], 3)
                self.assertEqual(metadata["score"], 48.8)

    def test_metadata_restores_preprocessing_and_rejects_inconsistent_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best"
            saved = arguments("--max_words", "32", "--max_frames", "12",
                              "--slice_framepos", "2", "--text_pool_type", "transf_avg")
            write_checkpoint_metadata(path, saved, "titles")
            state = {"sentence_position_embeddings.weight": torch.zeros(30, 64)}
            config, _ = resolve_checkpoint_config(arguments(), state, path, "titles", Mock())
            self.assertEqual((config.max_words, config.max_frames, config.slice_framepos),
                             (32, 12, 2))
            state["transformerClip.resblocks.0.attn.in_proj_weight"] = torch.zeros(1)
            with self.assertRaisesRegex(ValueError, "Metadata/weights disagree"):
                resolve_checkpoint_config(arguments(), state, path, "titles", Mock())

    def test_select_old_titles_best_uses_original_queries_not_last_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pytorch_model.bin.0").write_bytes(b"epoch zero")
            (root / "pytorch_model.bin.4").write_bytes(b"epoch four")
            args = arguments("--aug_json_path", "do_not_use_for_selection.json")
            args.titles_model = str(root / "pytorch_best_model")

            def load(config, path, device):
                self.assertIsNone(config.aug_json_path)
                config.sim_header, config.interaction = "meanP", "dp"
                return 0 if path.endswith(".0") else 4

            def scores(model, loader, device, branch, original_only):
                self.assertFalse(branch)
                self.assertTrue(original_only)
                return np.eye(3) if model == 0 else 1 - np.eye(3)

            with patch("eval_retrieval._load_model", side_effect=load), \
                    patch("eval_retrieval._make_loader"), \
                    patch("eval_retrieval.calculate_similarities", side_effect=scores):
                selection = select_best_titles(args, torch.device("cpu"), Mock())
            self.assertEqual(len(selection), 2)
            self.assertEqual((root / "pytorch_best_model").read_bytes(), b"epoch zero")
            metadata = json.loads((root / "pytorch_best_model.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["epoch"], 0)
            self.assertEqual(metadata["config"]["sim_header"], "meanP")


class MetricTests(unittest.TestCase):
    def test_legacy_preserved_and_new_protocol_has_exactly_one_rank_per_query(self):
        scores = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        self.assertEqual(len(compute_metrics(scores)["cols"]), 5)
        stable = compute_metrics_one_rank(scores)
        self.assertEqual(stable["cols"], [0, 1, 0])
        self.assertEqual(len(stable["cols"]), 3)
        self.assertAlmostEqual(stable["R1"], 200 / 3)

    def test_protocols_identical_without_ties(self):
        scores = np.random.RandomState(42).rand(13, 13)
        for key in ("R1", "R5", "R10", "MR", "MeanR"):
            self.assertAlmostEqual(compute_metrics(scores)[key], compute_metrics_one_rank(scores)[key])

    def test_training_reference_matrix_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            matrices = {"video": np.eye(3), "titles": np.eye(3) * .5}
            for branch, scores in matrices.items():
                np.save(Path(directory) / ("msrvtt_" + branch + "_matrix.npy"), scores)
            result = _compare_reference(directory, matrices, directory, Mock())
            self.assertTrue(all(value["allclose_atol_1e-6"] for value in result.values()))
            self.assertTrue((Path(directory) / "train_parity.json").is_file())


@unittest.skipUnless(importlib.util.find_spec("boto3") and importlib.util.find_spec("requests"),
                     "Install the original repo boto3/requests dependencies for real-model parity tests.")
class RealModelParityTests(unittest.TestCase):
    """Use real Cap4Video encoders/co-attention/WTI with a tiny random CLIP.

    No pretrained download, trained checkpoint, or video dataset is required.
    Compare against the actual _run_on_single_gpu functions used by do_train.
    """

    def _exercise(self, device):
        from modules.module_clip import CLIP
        from modules.module_cross import CrossConfig
        from modules.modeling_tv_titles_video import CLIP4Clip
        from train_video import _run_on_single_gpu as video_reference
        from train_titles import _run_on_single_gpu as titles_reference

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(42)
        args = arguments("--sim_header", "seqTransf", "--interaction", "wti",
                         "--text_pool_type", "transf_avg", "--cross_num_hidden_layers", "2")
        base = CLIP(embed_dim=64, image_resolution=8, vision_layers=1, vision_width=64,
                    vision_patch_size=4, context_length=8, vocab_size=32,
                    transformer_width=64, transformer_heads=1, transformer_layers=1)
        cross = CrossConfig(32, hidden_size=64, num_attention_heads=1, max_position_embeddings=8)
        n, variants, words = 3, 7, 6
        ids = torch.randint(2, 30, (n, variants, words))
        ids[:, :, -1] = 31
        titles = torch.randint(2, 30, (n, 3, words))
        titles[:, :, -1] = 31
        dataset = TensorDataset(ids, torch.ones_like(ids), torch.zeros_like(ids),
                                torch.randn(n, 1, 2, 1, 3, 8, 8),
                                torch.ones(n, 1, 2, dtype=torch.long),
                                titles, torch.ones_like(titles))
        loader = DataLoader(dataset, batch_size=2)
        for video_branch, reference in ((True, video_reference), (False, titles_reference)):
            config = copy.copy(args)
            if not video_branch:
                config.sim_header, config.interaction = "meanP", "dp"
            model = CLIP4Clip(copy.deepcopy(cross), dict(base.state_dict()), config)
            if device.type == "cpu":
                model.float()
            model = model.to(device).eval()
            lists_t, lists_v, lists_title = [], [], []
            outputs_t, outputs_v, outputs_title = [], [], []
            with torch.no_grad():
                for batch in loader:
                    batch = tuple(tensor.to(device) for tensor in batch)
                    original_ids, masks, _, video, video_mask, title_ids, title_mask = batch
                    text, visual, title = model.get_text_video_title_output(
                        original_ids[:, :1].contiguous(), video, title_ids,
                        title_mask=title_mask, text_mask=masks[:, :1], train_video=video_branch)
                    lists_t.append((masks[:, :1],))
                    lists_v.append((video_mask,))
                    lists_title.append((title_mask,))
                    outputs_t.append(text)
                    outputs_v.append(visual)
                    outputs_title.append(title)
                expected = np.concatenate(reference(
                    model, lists_t, lists_v, lists_title, outputs_t, outputs_v, outputs_title), axis=0)
            baseline = calculate_similarities(model, loader, device, video_branch, original_only=True)
            augmented = calculate_similarities(model, loader, device, video_branch)
            with self.subTest(video_branch=video_branch):
                np.testing.assert_array_equal(baseline, expected)
                np.testing.assert_array_equal(augmented[::variants], expected)

    def test_cpu_both_branches_match_train_and_igsa_keeps_original(self):
        self._exercise(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_mixed_precision_matches_train_and_igsa_keeps_original(self):
        self._exercise(torch.device("cuda:0"))

    def test_real_factory_cannot_hide_missing_checkpoint_weights(self):
        from modules.module_clip import CLIP
        from modules.module_cross import CrossConfig
        from modules.modeling_tv_titles_video import CLIP4Clip
        from eval_retrieval import _load_model

        args = arguments("--sim_header", "seqTransf", "--interaction", "wti",
                         "--text_pool_type", "transf_avg", "--cross_num_hidden_layers", "2")
        args._eval_branch = "video"
        base = CLIP(embed_dim=64, image_resolution=8, vision_layers=1, vision_width=64,
                    vision_patch_size=4, context_length=8, vocab_size=32,
                    transformer_width=64, transformer_heads=1, transformer_layers=1)
        cross = CrossConfig(32, hidden_size=64, num_attention_heads=1, max_position_embeddings=8)
        source = CLIP4Clip(copy.deepcopy(cross), dict(base.state_dict()), args)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(CLIP, "get_config", return_value=dict(base.state_dict())), \
                patch.object(CrossConfig, "get_config", return_value=(cross, None)):
            path = Path(directory) / "model.bin"
            torch.save(source.state_dict(), path)
            loaded = _load_model(copy.copy(args), str(path), torch.device("cpu"))
            for key, value in source.state_dict().items():
                torch.testing.assert_close(value, loaded.state_dict()[key])
            incomplete = dict(source.state_dict())
            del incomplete["co_connetion_transformer_model_block.0.biattention.query1.weight"]
            torch.save(incomplete, path)
            with self.assertRaisesRegex(ValueError, "Checkpoint/config mismatch"):
                _load_model(copy.copy(args), str(path), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
