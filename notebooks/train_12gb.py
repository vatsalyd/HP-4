"""Run the pinned official trainer with a small, explicit trainable parameter set.

No LoRA/quantization package is needed. A normal full Parler checkpoint is saved.
This wrapper is part of the training recipe and must match across data controls.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import sys
from pathlib import Path


def install_dataset_metadata_compat(data_module):
    """Support audio folders with embedded metadata in the pinned upstream loader.

    That revision indexes metadata_dataset_names even when its default is None.
    Normalize its single-dataset strings to aligned lists and explicitly represent
    the absent metadata source as None per dataset. Never load a second dataset.
    The vendor checkout remains unchanged; this wrapper is hashed in source_pins.
    """
    original = data_module.convert_dataset_str_to_list

    def convert(dataset_names, dataset_config_names, metadata_dataset_names=None,
                splits=None, dataset_samples=None, default_split="train"):
        if metadata_dataset_names is None:
            if isinstance(dataset_names, str):
                dataset_names = dataset_names.split("+")
                dataset_config_names = dataset_config_names.split("+")
                splits = splits.split("+") if splits is not None else None
                dataset_samples = dataset_samples.split("+") if dataset_samples is not None else None
            metadata_dataset_names = [None] * len(dataset_names)
        return original(dataset_names=dataset_names,
                        dataset_config_names=dataset_config_names,
                        metadata_dataset_names=metadata_dataset_names,
                        splits=splits, dataset_samples=dataset_samples,
                        default_split=default_split)

    data_module.convert_dataset_str_to_list = convert


def install_local_audio_loader(data_module, dataset_dir):
    """Route this run's local data through the same explicit loader as preflight."""
    from rime_dev import load_training_audiofolder

    root = Path(dataset_dir).resolve()
    original = data_module.load_dataset

    def load(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() == root:
            if kwargs.get("streaming", False):
                raise ValueError("The complete local baseline is not a streaming dataset")
            return load_training_audiofolder(root, split=kwargs.get("split"))
        return original(path, *args, **kwargs)

    data_module.load_dataset = load


def install_codec_training_compat(codec, num_codebooks):
    """Adapt codec kwargs/shapes to the pinned trainer's EnCodec-style interface.

    Native Transformers DAC accepts n_quantizers and returns [batch, books, time].
    The trainer expects [frames, batch, books, time]. Tensor values and the codec
    weights are unchanged; the extra frame dimension is just a view.
    """
    original = codec.encode
    parameters = inspect.signature(original).parameters

    @functools.wraps(original)
    def encode(*args, **kwargs):
        if "bandwidth" not in parameters and "bandwidth" in kwargs:
            if kwargs.pop("bandwidth") is not None:
                raise ValueError("This codec does not support bandwidth; configure bandwidth=null")
        # DAC has no mask input. Microbatch 1 needs no cross-example padding mask.
        for name in ("padding_mask", "attention_mask"):
            if name not in parameters:
                kwargs.pop(name, None)
        for name in ("n_quantizers", "num_quantizers", "num_codebooks"):
            if name in parameters:
                if name in kwargs and kwargs[name] != num_codebooks:
                    raise ValueError("Codec quantizer count differs from the decoder")
                kwargs[name] = num_codebooks
                break
        if "return_dict" in parameters:
            kwargs["return_dict"] = True
        output = original(*args, **kwargs)
        codes = output["audio_codes"]
        if codes.ndim == 3:
            codes = codes.unsqueeze(0)
        if codes.ndim != 4 or codes.shape[0] != 1 or codes.shape[2] != num_codebooks:
            raise ValueError(f"Unexpected codec codes shape {codes.shape}; expected one frame and {num_codebooks} codebooks")
        return {**output, "audio_codes": codes}

    codec.encode = encode


def select_trainable_parts(model, last_layers):
    layers = model.decoder.model.decoder.layers
    if not 1 <= last_layers <= len(layers):
        raise ValueError(f"last_layers must be between 1 and {len(layers)}")
    model.requires_grad_(False)
    for layer in layers[-last_layers:]:
        layer.requires_grad_(True)
    model.decoder.model.decoder.layer_norm.requires_grad_(True)
    model.decoder.lm_heads.requires_grad_(True)
    names = [name for name, param in model.named_parameters() if param.requires_grad]
    return dict(last_decoder_layers=last_layers, decoder_layers_total=len(layers),
                trainable_parameter_names=names,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                total_parameters=sum(p.numel() for p in model.parameters()),
                frozen="all other parameters, including text encoder, codec and prompt embeddings",
                gradient_checkpointing="non-reentrant", optimizer="upstream AdamW")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-last-layers", type=int, default=1)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from rime_dev import write_json

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir = Path(config["output_dir"]).parent
    original_load = ParlerTTSForConditionalGeneration.from_pretrained.__func__
    original_checkpointing = ParlerTTSForConditionalGeneration.gradient_checkpointing_enable
    gradient_check = dict(backward_calls=0, finite_nonzero_gradient_seen=False)

    def check_gradient(grad):
        if not torch.isfinite(grad).all():
            raise RuntimeError("Non-finite training gradient; do not report this run as successful")
        gradient_check["backward_calls"] += 1
        gradient_check["finite_nonzero_gradient_seen"] |= bool(torch.count_nonzero(grad).item())
        return grad

    def load_selected(cls, *load_args, **load_kwargs):
        model = original_load(cls, *load_args, **load_kwargs)
        install_codec_training_compat(model.audio_encoder, model.decoder.config.num_codebooks)
        recipe = select_trainable_parts(model, args.train_last_layers)
        if not recipe["trainable_parameters"]:
            raise RuntimeError("No trainable parameters selected")
        write_json(run_dir / "trainable_parameters.json", recipe)
        print(f"Training {recipe['trainable_parameters']:,} / {recipe['total_parameters']:,} parameters", flush=True)
        # Verify that frozen input embeddings do not accidentally block learning.
        first_trainable = next(p for p in model.parameters() if p.requires_grad)
        first_trainable.register_hook(check_gradient)
        return model

    def checkpointing(self, gradient_checkpointing_kwargs=None):
        # Reentrant checkpointing can lose gradients when inputs/embeddings are frozen.
        kwargs = dict(gradient_checkpointing_kwargs or {})
        kwargs["use_reentrant"] = False
        return original_checkpointing(self, gradient_checkpointing_kwargs=kwargs)

    ParlerTTSForConditionalGeneration.from_pretrained = classmethod(load_selected)
    ParlerTTSForConditionalGeneration.gradient_checkpointing_enable = checkpointing
    from training import data as training_data
    install_dataset_metadata_compat(training_data)
    install_local_audio_loader(training_data, config["train_dataset_name"])
    from training.run_parler_tts_training import main as official_main
    sys.argv = ["run_parler_tts_training", str(config_path)]
    official_main()
    if not config.get("preprocessing_only", False):
        if not gradient_check["finite_nonzero_gradient_seen"]:
            raise RuntimeError("No finite nonzero gradient observed; training is not verified")
        write_json(run_dir / "gradient_check.json", gradient_check)


if __name__ == "__main__":
    main()
