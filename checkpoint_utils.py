"""Checkpoint provenance and per-branch configuration for reproducible eval."""

import copy
import hashlib
import json
from pathlib import Path
import re

import torch


MODEL_FIELDS = ("pretrained_clip_name", "sim_header", "interaction", "wti_arch",
                "cross_num_hidden_layers", "text_pool_type", "k", "loose_type",
                "linear_patch", "cross_model", "max_words", "max_frames",
                "feature_framerate", "eval_frame_order", "slice_framepos")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_checkpoint_metadata(path, args, branch, epoch=None, score=None, source=None):
    annotation = getattr(args, "val_csv", None)
    document = {
        "branch": branch, "epoch": epoch, "selection_metric": "original_text_to_video_R1_legacy",
        "score": score, "source_checkpoint": str(source) if source else None,
        "config": {key: getattr(args, key) for key in MODEL_FIELDS if hasattr(args, key)},
        "val_csv": annotation,
        "val_sha256": file_sha256(annotation) if annotation and Path(annotation).is_file() else None,
    }
    with open(str(path) + ".json", "w", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)


def save_best_checkpoint(args, model, branch, epoch=None, score=None, source=None):
    path = Path(args.output_dir) / branch / "pytorch_best_model"
    path.parent.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if hasattr(model, "module") else model
    torch.save(unwrapped.state_dict(), path)
    write_checkpoint_metadata(path, args, branch, epoch, score, source)
    return str(path)


def read_state_dict(path):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    if not isinstance(state, dict) or "clip.token_embedding.weight" not in state:
        raise ValueError("{} is not a Cap4Video model state_dict; do not use pytorch_opt.".format(path))
    return state


def _layer_count(state, prefix):
    indices = {int(match.group(1)) for key in state
               for match in [re.match(re.escape(prefix) + r"(\d+)\.", key)] if match}
    if not indices or indices != set(range(max(indices) + 1)):
        raise ValueError("Incomplete/non-contiguous checkpoint layers: " + prefix)
    return len(indices)


def resolve_checkpoint_config(args, state, path, branch, logger):
    """Prefer saved metadata; recover identifiable architecture from old weights.

    Parameter-free choices (e.g. dp versus ti, clip_top1 versus avg) cannot be
    recovered from tensor names. Without metadata these still need correct CLI
    values. Never guess a layer count from the other branch's training command.
    """
    config = copy.copy(args)
    if branch == "titles":
        config.sim_header = args.titles_sim_header
        config.interaction = args.titles_interaction
    for field in ("cross_num_hidden_layers", "text_pool_type"):
        override = getattr(args, branch + "_" + field, None)
        if override is not None:
            setattr(config, field, override)
    metadata = {}
    metadata_path = Path(str(path) + ".json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("branch") != branch:
            raise ValueError("Checkpoint metadata branch does not match " + branch)
    if args.checkpoint_config == "auto":
        for key in MODEL_FIELDS:
            if key in metadata.get("config", {}):
                setattr(config, key, metadata["config"][key])
        inferred = {}
        if any(key.startswith("transformerClip.resblocks.") for key in state):
            inferred["sim_header"] = "seqTransf"
            inferred["cross_num_hidden_layers"] = _layer_count(state, "transformerClip.resblocks.")
        elif any(key.startswith("lstm_visual.") for key in state):
            inferred["sim_header"] = "seqLSTM"
        elif any(key.startswith("cross.") for key in state):
            inferred["sim_header"] = "tightTransf"
            inferred["cross_num_hidden_layers"] = _layer_count(state, "cross.transformer.resblocks.")
        else:
            inferred["sim_header"] = "meanP"
        inferred["loose_type"] = inferred["sim_header"] != "tightTransf"
        if any(key.startswith("text_weight_fc.") for key in state):
            inferred["interaction"] = "wti"
            if "text_weight_fc.weight" in state:
                inferred["wti_arch"] = 1
            else:
                inferred["wti_arch"] = 3 if "text_weight_fc.4.weight" in state else 2
        else:
            inferred["interaction"] = "ti" if config.interaction == "ti" else "dp"
        if "sentence_position_embeddings.weight" in state:
            inferred["text_pool_type"] = "transf_avg"
        elif config.text_pool_type == "transf_avg":
            inferred["text_pool_type"] = "clip_top1"
        inferred["linear_patch"] = "3d" if "clip.visual.conv2.weight" in state else "2d"
        convolution = state.get("clip.visual.conv1.weight")
        if convolution is not None and convolution.shape[-1] in (16, 32):
            inferred["pretrained_clip_name"] = "ViT-B/{}".format(convolution.shape[-1])
        for key, value in inferred.items():
            saved = metadata.get("config", {}).get(key)
            if saved is not None and saved != value:
                raise ValueError("Metadata/weights disagree for {}: {} != {}".format(key, saved, value))
            if getattr(config, key, None) != value:
                logger.warning("%s: using checkpoint %s=%s instead of CLI value %s",
                               branch, key, value, getattr(config, key, None))
            setattr(config, key, value)
        if not metadata:
            logger.warning("%s: legacy checkpoint has no metadata. Architecture recovered from weights; "
                           "keep preprocessing and parameter-free options identical to training.", branch)
    logger.info("%s resolved configuration: %s", branch,
                {key: getattr(config, key) for key in MODEL_FIELDS})
    return config, metadata
