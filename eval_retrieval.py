"""Direct single-GPU MSRVTT evaluation of both Cap4Video branches, with IGSA."""

import copy
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from igsa import aggregate_branch


def _load_model(args, path, device):
    from modules.file_utils import PYTORCH_PRETRAINED_BERT_CACHE
    from modules.modeling_tv_titles_video import CLIP4Clip

    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or "clip.token_embedding.weight" not in state:
        raise ValueError("{} is not a Cap4Video model state_dict (do not use pytorch_opt)."
                         .format(path))
    # The factory can silently initialize absent weights. Check the actual
    # checkpoint *before* it adds CLIP/initialization tensors to the dictionary.
    checkpoint_keys = set(state)
    cache = args.cache_dir or os.path.join(str(PYTORCH_PRETRAINED_BERT_CACHE), "distributed")
    model = CLIP4Clip.from_pretrained(args.cross_model, cache_dir=cache,
                                    state_dict=state, task_config=args)
    missing = set(model.state_dict()) - checkpoint_keys
    if missing:
        raise ValueError("Checkpoint/config mismatch for {}. Missing weights: {}"
                         .format(path, ", ".join(sorted(missing)[:12])))
    return model.to(device).eval()


def calculate_similarities(model, dataloader, device, video_branch):
    """Cache features on CPU and score in batches; encode each gallery once.

    Flatten [B, variants, words] to [B*variants, 1, words] for queries only.
    Auxiliary captions stay [B, captions, words] and are never augmented.
    """
    query_cache, gallery_cache = [], []
    with torch.no_grad():
        for batch in dataloader:
            ids, masks, _, video, video_mask, titles, title_masks = batch
            ids = ids.reshape(-1, 1, ids.shape[-1]).to(device)
            masks = masks.reshape(-1, 1, masks.shape[-1])
            text = model.get_text_output(ids)
            query_cache.append((text.cpu(), masks))
            title_features = model.get_text_output(titles.to(device))
            if video_branch:
                if not torch.all(video_mask.reshape(video_mask.shape[0], -1).sum(-1) > 0):
                    raise ValueError("A video has no valid frames; check --features_path.")
                visual = model.get_video_output(video.to(device)).cpu()
            else:
                visual = torch.tensor([1])
            gallery_cache.append((visual, video_mask, title_features.cpu(), title_masks))

        rows = []
        similarity = (model.get_video_text_similarity_logits if video_branch
                      else model.get_titles_similarity_logits)
        for text, text_mask in query_cache:
            text, text_mask = text.to(device), text_mask.to(device)
            columns = []
            for visual, video_mask, titles, title_masks in gallery_cache:
                logits = similarity(text, visual.to(device), titles.to(device),
                                    text_mask, video_mask.to(device), title_masks.to(device),
                                    loose_type=model.loose_type)
                columns.append(logits.cpu().numpy())
            rows.append(np.concatenate(columns, axis=1))
    return np.concatenate(rows, axis=0)


def _report(scores, label, logger):
    from metrics import compute_metrics

    result = {}
    for direction, matrix in (("text_to_video", scores), ("video_to_text", scores.T)):
        metrics = compute_metrics(matrix)
        # Native Python scalars make metrics.json portable across NumPy versions.
        result[direction] = {key: float(metrics[key])
                             for key in ("R1", "R5", "R10", "MR", "MeanR")}
        logger.info("%s %s: R@1 %.2f | R@5 %.2f | R@10 %.2f | MedR %.1f | MeanR %.2f",
                    label, direction, *(result[direction][key]
                                        for key in ("R1", "R5", "R10", "MR", "MeanR")))
    return result


def evaluate(args):
    from dataloaders.dataloader_msrvtt_retrieval import MSRVTT_DataLoader
    from modules.tokenization_clip import SimpleTokenizer
    from util import get_logger

    if args.datatype != "msrvtt":
        raise ValueError("Direct evaluation currently supports --datatype msrvtt only.")
    if args.do_train:
        raise ValueError("eval_retrieval.py is inference-only; remove --do_train.")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Use python eval_retrieval.py (one GPU), not a multi-process launcher.")
    video_path = args.video_model or args.init_model
    titles_path = args.titles_model
    for option, path in (("--video_model (or --init_model)", video_path),
                         ("--titles_model", titles_path)):
        if not path or not os.path.isfile(path):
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

    dataset = MSRVTT_DataLoader(
        csv_path=args.val_csv, features_path=args.features_path, tokenizer=SimpleTokenizer(),
        max_words=args.max_words, max_frames=args.max_frames,
        feature_framerate=args.feature_framerate, frame_order=args.eval_frame_order,
        slice_framepos=args.slice_framepos, aug_json_path=args.aug_json_path, fqs_k=args.fqs_k)
    loader = DataLoader(dataset, batch_size=args.batch_size_val, shuffle=False,
                        num_workers=args.num_thread_reader, drop_last=False)
    n_queries, n_variants = len(dataset), dataset.n_variants
    logger.info("Gallery: %d videos | Queries: %d originals x %d variants",
                n_queries, n_queries, n_variants)
    logger.info("IGSA: %s | strategy: %s | fusion weights: %.2f / %.2f",
                bool(args.aug_json_path), args.aggregation_strategy,
                args.fusion_video_weight, 1 - args.fusion_video_weight)
    metrics, matrices, originals = {}, {}, {}
    for branch, path in (("video", video_path), ("titles", titles_path)):
        config = copy.copy(args)
        if branch == "titles":
            config.sim_header = args.titles_sim_header
            config.interaction = args.titles_interaction
        logger.info("Loading %s checkpoint: %s (sim_header=%s, interaction=%s, pool=%s)",
                    branch, path, config.sim_header, config.interaction, config.text_pool_type)
        model = _load_model(config, path, device)
        dataset.load_video = branch == "video"
        raw = calculate_similarities(model, loader, device, video_branch=branch == "video")
        del model
        torch.cuda.empty_cache()
        scores = aggregate_branch(raw, n_queries, n_variants, args.aggregation_strategy)
        original = raw.reshape(n_queries, n_variants, n_queries)[:, 0, :]
        np.save(os.path.join(args.output_dir, "msrvtt_{}_raw.npy".format(branch)), raw)
        np.save(os.path.join(args.output_dir, "msrvtt_{}_matrix.npy".format(branch)), scores)
        matrices[branch], originals[branch] = scores, original
        metrics[branch] = _report(scores, branch, logger)

    weight = args.fusion_video_weight
    # Preserve Cap4Video's native score fusion, not MUSE's z-score normalization.
    fused = weight * matrices["video"] + (1 - weight) * matrices["titles"]
    np.save(os.path.join(args.output_dir, "msrvtt_fusion_matrix.npy"), fused)
    metrics["fusion"] = _report(fused, "Cap4Video + IGSA" if args.aug_json_path else "Cap4Video", logger)
    if args.aug_json_path:
        original = weight * originals["video"] + (1 - weight) * originals["titles"]
        np.save(os.path.join(args.output_dir, "msrvtt_original_fusion_matrix.npy"), original)
        metrics["original_fusion"] = _report(original, "Original-query baseline", logger)

    document = {"config": vars(args), "video_ids": dataset.video_ids,
                "query_variants": dataset.query_variants, "metrics": metrics}
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
    logger.info("Saved scores and metrics to %s", args.output_dir)
    return metrics


if __name__ == "__main__":
    from train import get_args
    evaluate(get_args())
