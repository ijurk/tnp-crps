"""Shared configuration, model loading and evaluation utilities."""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, List, Optional

import hiyapyco
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tnp.data.base import Batch
from tnp.utils.experiment_utils import deep_convert_dict, extract_config
from tnp_crps.models.tnp_crps import DirectTNP
from tnp_crps.utils.np_functions import np_pred_fn


def load_merged_config(
    *,
    config_paths: List[str],
    overrides: Optional[List[str]] = None,
):
    raw_config = deep_convert_dict(
        hiyapyco.load(
            config_paths,
            method=hiyapyco.METHOD_MERGE,
            usedefaultyamlloader=True,
        )
    )

    config, _ = extract_config(
        raw_config,
        config_changes=overrides or [],
        combine_default=True,
    )
    OmegaConf.resolve(config)
    return config


def apply_eval_kernel(config: Any, kernel_name: str) -> None:
    """Restrict generator to one kernel unless kernel_name == mixture."""
    if kernel_name in {"mixture", "mixed", "all"}:
        return

    if not hasattr(config, kernel_name):
        raise KeyError(
            f"Unknown kernel_name={kernel_name}. "
            f"Expected one of rbf_kernel, matern12_kernel, matern32_kernel, "
            f"matern52_kernel, periodic_kernel, or mixture."
        )

    kernel_cfg = OmegaConf.to_container(getattr(config, kernel_name), resolve=True)

    for split in ("train", "val", "test"):
        if hasattr(config.generators, split):
            config.generators[split].kernel = [kernel_cfg]


def apply_eval_dataset_overrides(
    config: Any,
    *,
    samples_per_eval_set: Optional[int],
    eval_batch_size: Optional[int],
) -> None:
    """Set evaluation sample count and batch size before generator instantiation."""
    if samples_per_eval_set is not None:
        config.generators.test.samples_per_epoch = int(samples_per_eval_set)

    if eval_batch_size is not None:
        config.generators.test.batch_size = int(eval_batch_size)


def move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    batch_kwargs = {}

    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name)
        if torch.is_tensor(value):
            value = value.to(device, non_blocking=True)
        batch_kwargs[field.name] = value

    return type(batch)(**batch_kwargs)


def load_model_state(model: torch.nn.Module, checkpoint_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    attempts = []

    attempts.append(("direct", state_dict))

    if any(key.startswith("model.") for key in state_dict.keys()):
        attempts.append(
            (
                "strip_model_prefix",
                {
                    key[len("model.") :]: value
                    for key, value in state_dict.items()
                    if key.startswith("model.")
                },
            )
        )

    if any(key.startswith("lit_model.model.") for key in state_dict.keys()):
        attempts.append(
            (
                "strip_lit_model_model_prefix",
                {
                    key[len("lit_model.model.") :]: value
                    for key, value in state_dict.items()
                    if key.startswith("lit_model.model.")
                },
            )
        )

    last_error = None

    for attempt_name, candidate_state in attempts:
        try:
            model.load_state_dict(candidate_state, strict=True)
            print(f"Loaded checkpoint using state_dict mode: {attempt_name}")
            return
        except RuntimeError as exc:
            last_error = exc

    raise RuntimeError(
        f"Failed to load checkpoint into model. checkpoint_path={checkpoint_path}\n"
        f"Last error:\n{last_error}"
    )


@torch.no_grad()
def sample_model(
    *,
    model: torch.nn.Module,
    batch: Batch,
    num_eval_samples: int,
) -> torch.Tensor:
    """Return samples with shape [M, B, Nt, Dy]."""
    if isinstance(model, DirectTNP):
        return model.sample(
            xc=batch.xc,
            yc=batch.yc,
            xt=batch.xt,
            num_samples=num_eval_samples,
        )

    pred_dist = np_pred_fn(
        model=model,
        batch=batch,
        num_samples=num_eval_samples,
    )
    return pred_dist.sample((num_eval_samples,))


def load_models(
    *,
    model_entries: List[Dict[str, Any]],
    base_generator_config: str,
    device: torch.device,
) -> List[Dict[str, Any]]:
    loaded = []

    for model_entry in model_entries:
        model_name = model_entry["name"]
        model_config = model_entry["model_config"]
        checkpoint_path = model_entry["checkpoint_path"]
        overrides = list(model_entry.get("overrides", []) or [])

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

        config = load_merged_config(
            config_paths=[base_generator_config, model_config],
            overrides=overrides,
        )

        model = instantiate(config.model)
        load_model_state(model, checkpoint_path)
        model.to(device)
        model.eval()

        loaded.append(
            {
                "name": model_name,
                "model": model,
                "checkpoint_path": checkpoint_path,
                "show_sample_paths": bool(model_entry.get("show_sample_paths", True)),
            }
        )

        print(f"Loaded plotting model: {model_name}")

    return loaded
