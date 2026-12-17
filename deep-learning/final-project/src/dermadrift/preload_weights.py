"""Download every encoder this project uses into the Hugging Face cache and check it loads.

Image encoders are built with the official ``get_extractor`` (mode ``cls_grid``) on the
CPU and run on one blank image. The SigLIP 2 text tower and its tokenizer are loaded
too, because the text term encodes class descriptions with them.

    scripts/run.sh dermadrift.preload_weights

Prints one ``OK`` line per model and exits with status 1 if any model fails.

The SigLIP 2 tokenizer is loaded with ``Siglip2Tokenizer``: in transformers 5.2
``AutoTokenizer`` and ``AutoProcessor`` fail on this checkpoint (its config says
``model_type: siglip``, which maps to no tokenizer). ``Siglip2Tokenizer`` is the Gemma
tokenizer plus the lowercasing SigLIP 2 was trained with.
"""

from __future__ import annotations

import sys
import traceback

import torch
from src.extractors import BACKBONE_DEFAULTS, get_extractor
from transformers import Siglip2Tokenizer, SiglipModel

IMAGE_BACKBONES = ["dinov3", "siglip2", "clip", "mocov3"]
SIGLIP2_NAME = BACKBONE_DEFAULTS["siglip2"]


def main() -> None:
    failed: list[str] = []

    for backbone in IMAGE_BACKBONES:
        name = BACKBONE_DEFAULTS[backbone]
        try:
            extractor = get_extractor(backbone=backbone, mode="cls_grid").eval()
            with torch.no_grad():
                features = extractor(torch.zeros(size=(1, 3, 224, 224)))
            shapes = {key: tuple(value.shape) for key, value in features.items()}
            print(f"OK {backbone} ({name}): features {shapes}", flush=True)
        except Exception:  # noqa: BLE001
            # Catch everything so every model is tried; the run still exits 1 below.
            failed.append(backbone)
            print(
                f"FAIL {backbone} ({name})",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            if backbone == "dinov3":
                print(
                    f"hint: {name} is gated on Hugging Face. Accept the license on "
                    f"https://huggingface.co/{name} and log in on this machine "
                    "with `uv run hf auth login`.",
                    file=sys.stderr,
                    flush=True,
                )

    try:
        tokenizer = Siglip2Tokenizer.from_pretrained(
            pretrained_model_name_or_path=SIGLIP2_NAME
        )
        text_model = SiglipModel.from_pretrained(
            pretrained_model_name_or_path=SIGLIP2_NAME
        ).text_model.eval()
        # SigLIP 2 was trained on text padded to 64 tokens; the checkpoint pads right.
        tokens = tokenizer(
            text=["a photo of a skin lesion"],
            padding="max_length",
            max_length=64,
            return_tensors="pt",
        )
        with torch.no_grad():
            pooled = text_model(input_ids=tokens["input_ids"]).pooler_output
        print(
            f"OK siglip2 text tower + {type(tokenizer).__name__} ({SIGLIP2_NAME}): "
            f"padding side {tokenizer.padding_side}, pooled {tuple(pooled.shape)}",
            flush=True,
        )
    except Exception:  # noqa: BLE001
        failed.append("siglip2-text")
        print(
            f"FAIL siglip2 text tower + tokenizer ({SIGLIP2_NAME})",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc()

    if failed:
        print(
            f"failed: {', '.join(failed)}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
    print("all encoders loaded", flush=True)


if __name__ == "__main__":
    main()
