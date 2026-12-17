"""SigLIP 2 text features for the text term, and a cosine table of images against them.

Four modes, run from the project root:

    # 1. Class names: write data/text/class_names.jsonl from classes.json, then its features.
    scripts/run.sh dermadrift.text_features --class_names

    # 1b. Class text bank: 4 texts per class (CLASS_BANK_KINDS), 28 rows with a "kind" field,
    #     written to data/text/class_bank.jsonl, then its features.
    scripts/run.sh dermadrift.text_features --class_bank

    # 2. Any JSONL file with one {"label": int, "text": str} per line.
    scripts/run.sh dermadrift.text_features --input data/text/x.jsonl --output data/text/x.pt

    # 3. Mean cosine between the images of every class folder and the texts of every label.
    scripts/run.sh dermadrift.text_features --score_images data/dermamnist/train \
        --text_features data/text/class_names.pt

Output file of modes 1, 1b and 2:
    {"model": str, "texts": list[str], "labels": LongTensor[N], "features": FloatTensor[N, C]}
Features are the SigLIP 2 text embeddings (get_text_features), L2-normalized.

Tokenization follows the SigLIP 2 training setup: lowercased text, padded to 64 tokens.
The text tower pools the last position, which is padding for short texts, so the
padding length must be 64. Texts longer than 64 tokens raise an error instead of
being truncated. transformers 5.2.0 cannot build AutoTokenizer / AutoProcessor for
this checkpoint, and GemmaTokenizer does not lowercase, so Siglip2Tokenizer is used.

Images (mode 3) go through the same path as the real images of the distillation:
resize the shorter side to --res, center crop --res, center crop --crop_res. The
image embedding is get_image_features (the vision pooler_output), which equals
location 0 of the official SigLIP2FeatureExtractor cls_grid output.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from src.augmentation import build_aug
from src.datasets import ClassFolder, class_dirs
from src.extractors import BACKBONE_DEFAULTS
from transformers import Siglip2Tokenizer, SiglipModel

MODEL_NAME = BACKBONE_DEFAULTS["siglip2"]
MAX_TOKENS = 64
CLASS_NAME_TEMPLATE = "a dermoscopic image of {name}."
CLASSES_JSON = Path("data/dermamnist/classes.json")
CLASS_NAMES_JSONL = Path("data/text/class_names.jsonl")
CLASS_BANK_JSONL = Path("data/text/class_bank.jsonl")

# Class-level prompt variants. "template" is CLASS_NAME_TEMPLATE; "lay" is one
# plain-language sentence per class (label order) about the typical dermoscopic look,
# written from standard dermatology knowledge. text_probe q3 measures each of them.
PROMPT_TEMPLATES = {
    "template": CLASS_NAME_TEMPLATE,
    "plain": "{name}",
    "photo_skin_lesion": "a photo of {name}, a type of skin lesion.",
}
LAY_DESCRIPTIONS = [
    (
        "a dermoscopic image of a rough, scaly pink or red patch on sun-damaged skin"
        " with white scale and fine wavy red vessels around hair follicles."
    ),
    (
        "a dermoscopic image of a shiny pearly pink bump with branching tree-like red"
        " vessels, blue-gray blotches and sometimes a small ulcer."
    ),
    (
        "a dermoscopic image of a waxy stuck-on brown spot with sharp edges, small white"
        " dots and dark plugged openings, or a flat light-brown sun spot."
    ),
    (
        "a dermoscopic image of a small firm pink-brown bump with a central white"
        " scar-like patch surrounded by a faint brown ring."
    ),
    (
        "a dermoscopic image of an asymmetric dark spot with irregular borders and"
        " uneven black, brown, blue-gray and white areas, streaks and dots."
    ),
    (
        "a dermoscopic image of a small symmetric round brown mole with even color,"
        " smooth regular borders and a uniform net-like pattern."
    ),
    (
        "a dermoscopic image of a sharply bordered red, purple or dark blue spot made of"
        " round blood-filled pools separated by pale lines."
    ),
]
# Order of the bank rows: kind-major, so within one class the text index is the kind index.
CLASS_BANK_KINDS = (*PROMPT_TEMPLATES, "lay")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--class_names",
        action="store_true",
        help=f"Write {CLASS_NAMES_JSONL} from {CLASSES_JSON} and its features.",
    )
    mode.add_argument(
        "--class_bank",
        action="store_true",
        help=f"Write {CLASS_BANK_JSONL} (4 texts per class) and its features.",
    )
    mode.add_argument("--input", help="JSONL file of {label, text}.")
    mode.add_argument("--score_images", help="ImageFolder root to score.")
    parser.add_argument("--output", help="Feature file; default: --input with .pt.")
    parser.add_argument(
        "--text_features",
        default="data/text/class_names.pt",
        help="Feature file for --score_images.",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=50,
        help="Images sampled per class folder for --score_images.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the image sample for --score_images.",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=256,
        help="Same as the distillation --res.",
    )
    parser.add_argument(
        "--crop_res",
        type=int,
        default=224,
        help="Same as the distillation --crop_res.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    args = parser.parse_args()

    model = (
        SiglipModel.from_pretrained(pretrained_model_name_or_path=MODEL_NAME)
        .to(device=args.device)
        .eval()
    )

    if args.score_images:
        bank = torch.load(f=args.text_features, map_location="cpu")
        if bank["model"] != MODEL_NAME:
            raise ValueError(f"{args.text_features} was computed with {bank['model']}")
        labels = sorted(set(bank["labels"].tolist()))
        aug = build_aug(name="none", crop_res=args.crop_res)
        generator = torch.Generator().manual_seed(args.seed)
        print(f"rows: image folders of {args.score_images}; columns: text labels")
        print(
            "cell: mean over images of the max cosine over the texts of that label",
            flush=True,
        )
        print(f"{'folder':>10} {'n':>4} " + " ".join(f"{label:>6}" for label in labels))
        for class_idx, folder in enumerate(class_dirs(root=args.score_images)):
            dataset = ClassFolder(
                root=args.score_images,
                class_idx=class_idx,
                res=args.res,
            )
            order = torch.randperm(n=len(dataset), generator=generator)
            images = torch.stack(
                tensors=[dataset[i][0] for i in order[: args.max_per_class].tolist()]
            )
            embeddings = []
            for start in range(
                0,
                len(images),
                args.batch_size,
            ):
                x = aug(images[start : start + args.batch_size].to(device=args.device))
                # SigLIP input normalization: [0, 1] -> [-1, 1].
                with torch.no_grad():
                    pooled = model.get_image_features(
                        pixel_values=2 * x - 1
                    ).pooler_output
                embeddings.append(F.normalize(input=pooled.float(), dim=-1).cpu())
            cosine = (
                torch.cat(tensors=embeddings) @ bank["features"].T
            )  # [images, texts]
            row = [
                cosine[:, bank["labels"] == label].max(dim=1).values.mean().item()
                for label in labels
            ]
            print(
                f"{folder:>10} {len(images):>4} "
                + " ".join(f"{value:6.4f}" for value in row)
            )
        return

    if args.class_names:
        classes = json.loads(CLASSES_JSON.read_text())["classes"]
        CLASS_NAMES_JSONL.parent.mkdir(parents=True, exist_ok=True)
        CLASS_NAMES_JSONL.write_text(
            data="".join(
                json.dumps(
                    obj={
                        "label": c["label"],
                        "text": CLASS_NAME_TEMPLATE.format(name=c["name"]),
                    }
                )
                + "\n"
                for c in classes
            )
        )
        print(f"wrote {len(classes)} lines to {CLASS_NAMES_JSONL}")
        input_path = CLASS_NAMES_JSONL
    elif args.class_bank:
        classes = json.loads(CLASSES_JSON.read_text())["classes"]
        rows = [
            {
                "label": c["label"],
                "kind": kind,
                "text": LAY_DESCRIPTIONS[c["label"]]
                if kind == "lay"
                else PROMPT_TEMPLATES[kind].format(name=c["name"]),
            }
            for kind in CLASS_BANK_KINDS
            for c in classes
        ]
        CLASS_BANK_JSONL.parent.mkdir(parents=True, exist_ok=True)
        CLASS_BANK_JSONL.write_text(
            data="".join(json.dumps(obj=row) + "\n" for row in rows)
        )
        print(f"wrote {len(rows)} lines to {CLASS_BANK_JSONL}")
        input_path = CLASS_BANK_JSONL
    else:
        input_path = Path(args.input)
    output_path = (
        Path(args.output) if args.output else input_path.with_suffix(suffix=".pt")
    )

    records = [
        json.loads(line) for line in input_path.read_text().splitlines() if line.strip()
    ]
    texts = [str(r["text"]) for r in records]
    tokenizer = Siglip2Tokenizer.from_pretrained(
        pretrained_model_name_or_path=MODEL_NAME
    )
    # Length check without truncation; the count includes the EOS token.
    lengths = [len(ids) for ids in tokenizer(text=texts)["input_ids"]]
    too_long = [(i, n) for i, n in enumerate(lengths) if n > MAX_TOKENS]
    if too_long:
        raise ValueError(
            f"{len(too_long)} texts exceed {MAX_TOKENS} tokens (index, tokens): {too_long[:10]}"
        )
    batches = []
    for start in range(
        0,
        len(texts),
        args.batch_size,
    ):
        input_ids = tokenizer(
            text=texts[start : start + args.batch_size],
            padding="max_length",
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )["input_ids"].to(device=args.device)
        with torch.no_grad():
            pooled = model.get_text_features(input_ids=input_ids).pooler_output
        batches.append(F.normalize(input=pooled.float(), dim=-1).cpu())
    features = torch.cat(tensors=batches)  # [N, C], L2-normalized, float32
    labels = torch.tensor(
        data=[int(r["label"]) for r in records],
        dtype=torch.long,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        obj={
            "model": MODEL_NAME,
            "texts": texts,
            "labels": labels,
            "features": features,
        },
        f=output_path,
    )
    print(
        f"wrote {output_path}: {len(texts)} texts, features {tuple(features.shape)},"
        f" labels {torch.bincount(input=labels).tolist()}"
    )


if __name__ == "__main__":
    main()
