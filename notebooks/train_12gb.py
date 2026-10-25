"""Run the pinned official trainer with a small, explicit trainable parameter set.

No LoRA/quantization package is needed. A normal full Parler checkpoint is saved.
This wrapper is part of the training recipe and must match across data controls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    parser.add_argument("--train-last-layers", type=int, default=2)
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
    from training.run_parler_tts_training import main as official_main
    sys.argv = ["run_parler_tts_training", str(config_path)]
    official_main()
    if not config.get("preprocessing_only", False):
        if not gradient_check["finite_nonzero_gradient_seen"]:
            raise RuntimeError("No finite nonzero gradient observed; training is not verified")
        write_json(run_dir / "gradient_check.json", gradient_check)


if __name__ == "__main__":
    main()
