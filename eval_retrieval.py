"""Direct single-GPU MSRVTT evaluation of both Cap4Video branches, with IGSA."""

import copy
import json
import logging
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from igsa import aggregate_branch
from checkpoint_utils import (MODEL_FIELDS, file_sha256, read_state_dict,
                              resolve_checkpoint_config, write_checkpoint_metadata)


def _load_model(args, path, device):
    from modules.file_utils import PYTORCH_PRETRAINED_BERT_CACHE
    from modules.modeling_tv_titles_video import CLIP4Clip

    state = read_state_dict(path)
    resolved, metadata = resolve_checkpoint_config(
        args, state, path, args._eval_branch, logging.getLogger("logger"))
    for key in MODEL_FIELDS:
        setattr(args, key, getattr(resolved, key))
    args.checkpoint_metadata = metadata
    cache = args.cache_dir or os.path.join(str(PYTORCH_PRETRAINED_BERT_CACHE), "distributed")
    # The legacy factory can log shape errors without raising, or initialize
    # missing weights. Preserve the original dictionary and reload it strictly.
    model = CLIP4Clip.from_pretrained(args.cross_model, cache_dir=cache,
                                    state_dict=dict(state), task_config=args)
    load_weights_strict(model, state, path)
    return model.to(device).eval()


def load_weights_strict(model, state, path):
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError("Checkpoint/config mismatch for {}. No missing, unused or "
                         "wrong-shaped weights are allowed:\n{}".format(path, error)) from error


def calculate_similarities(model, dataloader, device, video_branch, original_only=False):
    """Use the exact original-query encoding call/order used by train eval.

    Encode augmentations separately in batches of B, never B*(k+1). Thus adding
    IGSA cannot change the original's CLIP batch size or its similarity batching.
    Gallery videos/captions remain unaugmented and are encoded only once.
    """
    query_caches, gallery_cache = None, []
    with torch.no_grad():
        for batch in dataloader:
            ids, masks, _, video, video_mask, titles, title_masks = batch
            n_variants = 1 if original_only else ids.shape[1]
            if query_caches is None:
                query_caches = [[] for _ in range(n_variants)]
            if video_branch:
                if not torch.all(video_mask.reshape(video_mask.shape[0], -1).sum(-1) > 0):
                    raise ValueError("A video has no valid frames; check --features_path.")
            text, visual, title_features = model.get_text_video_title_output(
                ids[:, :1].contiguous().to(device), video.to(device), titles.to(device),
                title_mask=title_masks.to(device), text_mask=masks[:, :1].to(device),
                train_video=video_branch)
            query_caches[0].append((text.cpu(), masks[:, :1].contiguous()))
            gallery_cache.append((visual.cpu(), video_mask, title_features.cpu(), title_masks))
            for index in range(1, n_variants):
                text = model.get_text_output(ids[:, index:index + 1].contiguous().to(device))
                query_caches[index].append((text.cpu(), masks[:, index:index + 1].contiguous()))

        similarity = (model.get_video_text_similarity_logits if video_branch
                      else model.get_titles_similarity_logits)
        variants = []
        for query_cache in query_caches:
            rows = []
            for text, text_mask in query_cache:
                text, text_mask = text.to(device), text_mask.to(device)
                columns = []
                for visual, video_mask, titles, title_masks in gallery_cache:
                    logits = similarity(text, visual.to(device), titles.to(device),
                                        text_mask, video_mask.to(device), title_masks.to(device),
                                        loose_type=model.loose_type)
                    columns.append(logits.cpu().numpy())
                rows.append(np.concatenate(columns, axis=1))
            variants.append(np.concatenate(rows, axis=0))
    # Keep the public raw-score format query-major, as in the original IGSA API.
    stacked = np.stack(variants, axis=1)
    return stacked.reshape(-1, stacked.shape[-1])


def _report(scores, label, logger, stable_results=None):
    from metrics import compute_metrics, compute_metrics_one_rank

    result = {}
    for direction, matrix in (("text_to_video", scores), ("video_to_text", scores.T)):
        metrics = compute_metrics(matrix)
        # Native Python scalars make metrics.json portable across NumPy versions.
        result[direction] = {key: float(metrics[key])
                             for key in ("R1", "R5", "R10", "MR", "MeanR")}
        logger.info("%s %s: R@1 %.2f | R@5 %.2f | R@10 %.2f | MedR %.1f | MeanR %.2f",
                    label, direction, *(result[direction][key]
                                        for key in ("R1", "R5", "R10", "MR", "MeanR")))
        stable = compute_metrics_one_rank(matrix)
        if stable_results is not None:
            stable_results[direction] = {key: float(stable[key])
                                         for key in ("R1", "R5", "R10", "MR", "MeanR")}
        if len(metrics["cols"]) != len(matrix):
            logger.warning("%s %s: legacy metric counted %d ranks for %d queries due to ties. "
                           "One-rank stable R@1=%.2f (see metrics_one_rank).",
                           label, direction, len(metrics["cols"]), len(matrix), stable["R1"])
    return result


def _make_loader(args, video_branch):
    from dataloaders.dataloader_msrvtt_retrieval import MSRVTT_DataLoader
    from modules.tokenization_clip import SimpleTokenizer

    dataset = MSRVTT_DataLoader(
        csv_path=args.val_csv, features_path=args.features_path, tokenizer=SimpleTokenizer(),
        max_words=args.max_words, max_frames=args.max_frames,
        feature_framerate=args.feature_framerate, frame_order=args.eval_frame_order,
        slice_framepos=args.slice_framepos, aug_json_path=args.aug_json_path, fqs_k=args.fqs_k,
        load_video=video_branch)
    return DataLoader(dataset, batch_size=args.batch_size_val, shuffle=False,
                      num_workers=args.num_thread_reader, drop_last=False)


def select_best_titles(args, device, logger):
    """Explicitly reconstruct a missing best titles file from OLD epoch files.

    Selection always uses original-query R@1, like do_train, never IGSA R@1.
    This is evaluation-based checkpoint selection, not retraining.
    """
    from metrics import compute_metrics

    requested = Path(args.titles_model)
    directory = requested if requested.is_dir() else requested.parent
    candidates = []
    for path in directory.glob("pytorch_model.bin.*"):
        suffix = path.name.rsplit(".", 1)[-1]
        if suffix.isdigit():
            candidates.append((int(suffix), path))
    if not candidates:
        raise ValueError("No titles pytorch_model.bin.<epoch> files found in " + str(directory))
    best_score, best_path, best_config, best_epoch = -1, None, None, None
    selection = []
    for epoch, path in sorted(candidates):
        config = copy.copy(args)
        config._eval_branch = "titles"
        config.aug_json_path = None
        model = _load_model(config, str(path), device)
        loader = _make_loader(config, False)
        original = calculate_similarities(model, loader, device, False, original_only=True)
        score = compute_metrics(original)["R1"]
        logger.info("Titles selection: epoch %d original T2V R@1=%.4f", epoch, score)
        selection.append({"epoch": epoch, "checkpoint": str(path), "original_R1_legacy": score})
        if score >= best_score:  # Same last-on-tie rule as training.
            best_score, best_path, best_config, best_epoch = score, path, config, epoch
        del model
        torch.cuda.empty_cache()
    destination = directory / "pytorch_best_model"
    shutil.copyfile(best_path, destination)
    write_checkpoint_metadata(destination, best_config, "titles", best_epoch, best_score, best_path)
    args.titles_model = str(destination)
    logger.info("Selected titles best checkpoint: %s -> %s", best_path, destination)
    return selection


def _compare_reference(reference_dir, originals, output_dir, logger):
    result = {}
    for branch, current in originals.items():
        path = Path(reference_dir) / ("msrvtt_" + branch + "_matrix.npy")
        if not path.is_file():
            raise ValueError("Missing training reference matrix: " + str(path))
        reference = np.load(path)
        if reference.shape != current.shape:
            raise ValueError("Reference/current score shape differs for " + branch)
        difference = np.abs(reference - current)
        result[branch] = {
            "max_abs_difference": float(difference.max()),
            "mean_abs_difference": float(difference.mean()),
            "allclose_atol_1e-6": bool(np.allclose(reference, current, rtol=0, atol=1e-6)),
            "changed_top1_queries": int(np.sum(reference.argmax(1) != current.argmax(1))),
        }
        logger.info("Training matrix parity %s: %s", branch, result[branch])
    logger.warning("Reference .npy files have no checkpoint/row metadata: ensure they came "
                   "from these exact checkpoints and the same annotation order.")
    with open(Path(output_dir) / "train_parity.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return result


def evaluate(args):
    from util import get_logger

    if args.datatype != "msrvtt":
        raise ValueError("Direct evaluation currently supports --datatype msrvtt only.")
    if args.do_train:
        raise ValueError("eval_retrieval.py is inference-only; remove --do_train.")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Use python eval_retrieval.py (one GPU), not a multi-process launcher.")
    video_path = args.video_model or args.init_model
    titles_path = args.titles_model
    for option, path in (("--video_model (or --init_model)", video_path), ("--titles_model", titles_path)):
        selecting_titles = option == "--titles_model" and args.select_best_titles
        if not path or (not selecting_titles and not os.path.isfile(path)):
            raise ValueError("{} must point to an existing model checkpoint: {}".format(option, path))
    if args.batch_size_val < 1 or args.max_words < 2 or args.max_frames < 1:
        raise ValueError("Need batch_size_val >= 1, max_words >= 2 and max_frames >= 1.")
    if not torch.cuda.is_available():
        raise RuntimeError("Cap4Video evaluation requires a CUDA GPU.")
    device = torch.device("cuda:0")
    args.local_rank, args.rank, args.world_size, args.n_gpu = 0, 0, 1, 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.makedirs(args.output_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.output_dir, "eval.log"))
    logger.info("Direct evaluation: no training, no distributed initialization.")
    logger.info("Primary metrics use the historical training protocol. "
                "metrics_one_rank also reports stable tie handling, separately.")
    selection = select_best_titles(args, device, logger) if args.select_best_titles else []
    titles_path = args.titles_model
    logger.info("IGSA: %s | strategy: %s | fusion weights: %.2f / %.2f",
                bool(args.aug_json_path), args.aggregation_strategy,
                args.fusion_video_weight, 1 - args.fusion_video_weight)
    metrics, stable_metrics, matrices, originals, resolved_configs = {}, {}, {}, {}, {}
    dataset = None

    def report(scores, label, key):
        stable_metrics[key] = {}
        metrics[key] = _report(scores, label, logger, stable_metrics[key])

    for branch, path in (("video", video_path), ("titles", titles_path)):
        config = copy.copy(args)
        config._eval_branch = branch
        if branch == "titles":
            config.sim_header = args.titles_sim_header
            config.interaction = args.titles_interaction
        logger.info("Loading %s checkpoint: %s", branch, path)
        model = _load_model(config, path, device)
        resolved_configs[branch] = {key: getattr(config, key) for key in MODEL_FIELDS}
        loader = _make_loader(config, branch == "video")
        if dataset is not None and loader.dataset.video_ids != dataset.video_ids:
            raise ValueError("Video and titles evaluation gallery orders differ.")
        dataset = loader.dataset
        n_queries, n_variants = len(dataset), dataset.n_variants
        logger.info("%s: %d videos, %d variants; max_words=%d, max_frames=%d, layers=%d",
                    branch, n_queries, n_variants, config.max_words, config.max_frames,
                    config.cross_num_hidden_layers)
        trained_hash = getattr(config, "checkpoint_metadata", {}).get("val_sha256")
        if trained_hash and trained_hash != file_sha256(args.val_csv):
            logger.warning("%s annotation hash differs from the saved training evaluation.", branch)
        raw = calculate_similarities(model, loader, device, video_branch=branch == "video")
        del model
        torch.cuda.empty_cache()
        scores = aggregate_branch(raw, n_queries, n_variants, args.aggregation_strategy)
        original = raw.reshape(n_queries, n_variants, n_queries)[:, 0, :]
        np.save(os.path.join(args.output_dir, "msrvtt_{}_raw.npy".format(branch)), raw)
        np.save(os.path.join(args.output_dir, "msrvtt_{}_matrix.npy".format(branch)), scores)
        np.save(os.path.join(args.output_dir, "msrvtt_{}_original_matrix.npy".format(branch)), original)
        matrices[branch], originals[branch] = scores, original
        report(original, branch + " original-query baseline", "original_" + branch)
        report(scores, branch, branch)

    weight = args.fusion_video_weight
    # Preserve Cap4Video's native score fusion, not MUSE's z-score normalization.
    fused = weight * matrices["video"] + (1 - weight) * matrices["titles"]
    np.save(os.path.join(args.output_dir, "msrvtt_fusion_matrix.npy"), fused)
    report(fused, "Cap4Video + IGSA" if args.aug_json_path else "Cap4Video", "fusion")
    original = weight * originals["video"] + (1 - weight) * originals["titles"]
    np.save(os.path.join(args.output_dir, "msrvtt_original_fusion_matrix.npy"), original)
    report(original, "Original-query baseline", "original_fusion")
    parity = (_compare_reference(args.reference_sim_dir, originals, args.output_dir, logger)
              if args.reference_sim_dir else None)

    document = {"config": vars(args), "video_ids": dataset.video_ids,
                "query_variants": dataset.query_variants, "metrics": metrics,
                "metrics_one_rank": stable_metrics, "resolved_model_configs": resolved_configs,
                "titles_selection": selection, "training_matrix_parity": parity,
                "metric_protocols": {"metrics": "legacy do_train (including historical ties)",
                                     "metrics_one_rank": "one rank per query; stable candidate-index ties"}}
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
    logger.info("Saved scores and metrics to %s", args.output_dir)
    return metrics


if __name__ == "__main__":
    from train import get_args
    evaluate(get_args())
