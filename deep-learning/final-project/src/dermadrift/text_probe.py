"""Feature analysis for the text term: do texts carry class signal in SigLIP 2 space,
and how separable are the DermaMNIST classes in each encoder's feature space.

CPU only. Run from the project root with the GPU hidden, for example:

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 scripts/run.sh dermadrift.text_probe embed \
        --encoder siglip2 --split val
    ... text_probe q1      # trial descriptions vs class names (29 train images)
    ... text_probe q2      # text-text cosine within and across classes
    ... text_probe q3      # zero-shot on val with class-level prompt variants
    ... text_probe q4 --max_per_class 300   # k-NN, centroid, linear probe per encoder
    ... text_probe q5      # the text feature files of the text-term runs, zero-shot on val
    ... text_probe summary --conclusion "..." --conclusion "..." --conclusion "..."

Every subcommand writes outputs/analysis/text_probe/<subcommand>.json; summary writes
summary.md from those files.

Image embeddings follow the distillation: the official ClassFolder transform with
res 224 (the DermaMNIST config), the official "none" augmentation (center crop 224),
the official extractor in mode cls_grid, location 0. For SigLIP 2 that is the pooled
image embedding the text term uses, for DINOv3 and CLIP the CLS hidden state.
Text embeddings follow text_features.py: Siglip2Tokenizer, padding to 64 tokens,
get_text_features(...).pooler_output, L2-normalized; texts over 64 tokens raise.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from src.augmentation import build_aug
from src.datasets import ClassFolder, class_dirs, class_image_paths
from src.extractors import BACKBONE_DEFAULTS, get_extractor
from torch import Tensor, nn
from transformers import Siglip2Tokenizer, SiglipModel

from dermadrift.text_features import LAY_DESCRIPTIONS, PROMPT_TEMPLATES

OUT_DIR = Path("outputs/analysis/text_probe")
CLASSES_JSON = Path("data/dermamnist/classes.json")
CLASS_NAMES_JSONL = Path("data/text/class_names.jsonl")
CLASS_NAMES_PT = Path("data/text/class_names.pt")
TRIAL_JSONL = Path("data/text/descriptions_trial.jsonl")
# Q5: the feature files the text-term runs read (dermadrift.text_features).
Q5_FILES = {
    "class_names": Path("data/text/class_names.pt"),
    "class_bank": Path("data/text/class_bank.pt"),
    "descriptions_pilot": Path("data/text/descriptions_pilot.pt"),
}
SIGLIP = BACKBONE_DEFAULTS["siglip2"]
MAX_TOKENS = 64
RES = 224
NUM_CLASSES = 7
ENCODERS = ("dinov3", "siglip2", "clip")
BANK_SIZES = (1, 4, 10, 30, 80, 300)


def embed_images(
    encoder: str,
    paths: list[str],
    batch_size: int,
) -> Tensor:
    """Raw (not normalized) location-0 features of cls_grid for every path, [N, C]."""
    extractor = get_extractor(backbone=encoder, mode="cls_grid").eval()
    # Same transform as the real images of the distillation (ClassFolder, res 224).
    # The folder only satisfies the constructor; the transform does not depend on it.
    transform = ClassFolder(
        root=str(CLASSES_JSON.parent / "val"),
        class_idx=0,
        res=RES,
    ).transform
    aug = build_aug(name="none", crop_res=RES)
    chunks = []
    for start in range(
        0,
        len(paths),
        batch_size,
    ):
        x = torch.stack(
            tensors=[
                transform(Image.open(fp=path).convert(mode="RGB"))
                for path in paths[start : start + batch_size]
            ]
        )
        with torch.inference_mode():
            grid = extractor(aug(x))["cls_grid"]
        chunks.append(
            grid.view(
                x.shape[0],
                -1,
                grid.shape[-1],
            )[:, 0].float()
        )
        print(f"{encoder}: {start + x.shape[0]}/{len(paths)} images", flush=True)
    return torch.cat(tensors=chunks)


def encode_texts(
    model: SiglipModel,
    tokenizer: Siglip2Tokenizer,
    texts: list[str],
) -> Tensor:
    """L2-normalized SigLIP 2 text embeddings, exactly as text_features.py computes them."""
    lengths = [len(ids) for ids in tokenizer(text=texts)["input_ids"]]
    too_long = [(i, n) for i, n in enumerate(lengths) if n > MAX_TOKENS]
    if too_long:
        raise ValueError(f"texts over {MAX_TOKENS} tokens (index, tokens): {too_long}")
    input_ids = tokenizer(
        text=texts,
        padding="max_length",
        max_length=MAX_TOKENS,
        return_tensors="pt",
    )["input_ids"]
    with torch.inference_mode():
        pooled = model.get_text_features(input_ids=input_ids).pooler_output
    return F.normalize(input=pooled.float(), dim=-1)


def class_metrics(pred: Tensor, labels: Tensor) -> dict[str, float | list[float]]:
    """Accuracy, balanced accuracy and per-class recall in percent."""
    recall = [
        100.0 * (pred[labels == c] == c).float().mean().item()
        for c in range(NUM_CLASSES)
        if (labels == c).any()
    ]
    return {
        "accuracy": 100.0 * (pred == labels).float().mean().item(),
        "balanced_accuracy": sum(recall) / len(recall),
        "recall": recall,
    }


def mean_auroc(scores: Tensor, labels: Tensor) -> tuple[float, list[float]]:
    """One-vs-rest AUROC of scores[:, c] for every class (Mann-Whitney U), in percent."""
    aucs = []
    for c in range(NUM_CLASSES):
        positive = labels == c
        ranks = scores[:, c].argsort().argsort().double() + 1.0
        n_pos = positive.sum().item()
        n_neg = len(labels) - n_pos
        u = ranks[positive].sum().item() - n_pos * (n_pos + 1) / 2
        aucs.append(100.0 * u / (n_pos * n_neg))
    return sum(aucs) / len(aucs), aucs


def class_scores(
    cosine: Tensor,
    text_labels: Tensor,
    reduce: str,
) -> Tensor:
    """[images, texts] cosine -> [images, 7] class score by max or mean over class texts."""
    columns = []
    for c in range(NUM_CLASSES):
        block = cosine[:, text_labels == c]
        columns.append(
            block.max(dim=1).values if reduce == "max" else block.nanmean(dim=1)
        )
    return torch.stack(tensors=columns, dim=1)


def fit_linear_probe(
    features: Tensor,
    labels: Tensor,
    l2: float,
    iterations: int,
) -> tuple[nn.Linear, float]:
    """Logistic regression with class-weighted cross entropy, full-batch LBFGS from zero."""
    counts = torch.bincount(input=labels, minlength=NUM_CLASSES).float()
    weight = len(labels) / (NUM_CLASSES * counts)
    probe = nn.Linear(in_features=features.shape[1], out_features=NUM_CLASSES)
    nn.init.zeros_(tensor=probe.weight)
    nn.init.zeros_(tensor=probe.bias)
    optimizer = torch.optim.LBFGS(
        params=probe.parameters(),
        lr=1.0,
        max_iter=iterations,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = (
            F.cross_entropy(
                input=probe(features),
                target=labels,
                weight=weight,
            )
            + 0.5 * l2 * probe.weight.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(closure=closure)
    return probe, closure().item()


def load_siglip_text() -> tuple[SiglipModel, Siglip2Tokenizer]:
    model = SiglipModel.from_pretrained(pretrained_model_name_or_path=SIGLIP).eval()
    tokenizer = Siglip2Tokenizer.from_pretrained(pretrained_model_name_or_path=SIGLIP)
    return model, tokenizer


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(name: str, obj: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.json"
    path.write_text(data=json.dumps(obj=obj, indent=2) + "\n")
    print(f"wrote {path}")


def cache_path(
    encoder: str,
    split: str,
    max_per_class: int,
) -> Path:
    suffix = f"_cap{max_per_class}" if max_per_class > 0 else ""
    return OUT_DIR / "embeddings" / f"{encoder}_{split}{suffix}.pt"


def run_embed(args: argparse.Namespace) -> None:
    path = cache_path(
        encoder=args.encoder,
        split=args.split,
        max_per_class=args.max_per_class,
    )
    if path.exists():
        print(f"{path} exists, skipping")
        return
    root = f"data/dermamnist/{args.split}"
    generator = torch.Generator().manual_seed(args.seed)
    paths: list[str] = []
    labels: list[int] = []
    for class_idx in range(len(class_dirs(root=root))):
        files = class_image_paths(root=root, class_idx=class_idx)
        if 0 < args.max_per_class < len(files):
            keep = torch.randperm(n=len(files), generator=generator)[
                : args.max_per_class
            ]
            files = [files[i] for i in sorted(keep.tolist())]
        paths += files
        labels += [class_idx] * len(files)
    start = time.time()
    features = embed_images(
        encoder=args.encoder,
        paths=paths,
        batch_size=args.batch_size,
    )
    seconds = time.time() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        obj={
            "encoder": args.encoder,
            "model": BACKBONE_DEFAULTS[args.encoder],
            "feature": "cls_grid location 0, raw (not normalized)",
            "split": args.split,
            "max_per_class": args.max_per_class,
            "seed": args.seed,
            "seconds": seconds,
            "threads": torch.get_num_threads(),
            "paths": paths,
            "labels": torch.tensor(data=labels, dtype=torch.long),
            "features": features,
        },
        f=path,
    )
    print(
        f"wrote {path}: {tuple(features.shape)} in {seconds:.0f} s"
        f" ({len(paths) / seconds:.1f} img/s)"
    )


def run_q1(args: argparse.Namespace) -> None:
    rows = read_jsonl(path=TRIAL_JSONL)
    labels = torch.tensor(data=[r["label"] for r in rows], dtype=torch.long)
    per_call = torch.tensor(data=[r["images_per_call"] for r in rows], dtype=torch.long)
    images = F.normalize(
        input=embed_images(
            encoder="siglip2",
            paths=[r["path"] for r in rows],
            batch_size=args.batch_size,
        ),
        dim=-1,
    )
    model, tokenizer = load_siglip_text()
    descriptions = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=[r["text"] for r in rows],
    )
    name_rows = read_jsonl(path=CLASS_NAMES_JSONL)
    names = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=[r["text"] for r in name_rows],
    )
    # Self-check: the stored class-name features of the text term must be reproduced.
    stored = torch.load(f=CLASS_NAMES_PT, map_location="cpu")["features"]
    names_match = torch.allclose(
        input=names,
        other=stored,
        atol=1e-5,
    )
    print(f"class-name features match {CLASS_NAMES_PT}: {names_match}")
    if not names_match:
        raise RuntimeError(f"text embeddings differ from {CLASS_NAMES_PT}")

    name_cosine = images @ names.T  # [29, 7]
    name_pred = name_cosine.argmax(dim=1)
    eye = torch.eye(n=len(rows), dtype=torch.bool)
    generator = torch.Generator().manual_seed(args.seed)
    result: dict = {
        "n_images": len(rows),
        "permutations": args.permutations,
        "seed": args.seed,
        "images_per_class": torch.bincount(
            input=labels, minlength=NUM_CLASSES
        ).tolist(),
        "class_name_features_match_stored": names_match,
        "class_names": {
            "own_cosine_mean": name_cosine[torch.arange(len(rows)), labels]
            .mean()
            .item(),
            "other_cosine_mean": name_cosine[
                F.one_hot(input=labels, num_classes=NUM_CLASSES) == 0
            ]
            .mean()
            .item(),
            "own_is_highest_fraction": (name_pred == labels).float().mean().item(),
            "nearest_text": class_metrics(pred=name_pred, labels=labels),
        },
        "subsets": {},
    }
    for subset, keep in {
        "all": torch.ones(len(rows), dtype=torch.bool),
        "images_per_call_1": per_call == 1,
        "images_per_call_10": per_call == 10,
    }.items():
        index = keep.nonzero().squeeze(dim=1)
        y = labels[index]
        cosine = images[index] @ descriptions[index].T  # [n, n], image i vs text j
        n = len(index)
        same = y[:, None] == y[None, :]
        sub_eye = eye[index][:, index]
        own = cosine.diagonal()
        # Leave the own description out, then the class score is the max cosine over the
        # remaining descriptions of that class (as in the text term).
        masked = cosine.masked_fill(mask=sub_eye, value=float("-inf"))
        pred = class_scores(
            cosine=masked,
            text_labels=y,
            reduce="max",
        ).argmax(dim=1)
        pred_mean = class_scores(
            cosine=cosine.masked_fill(mask=sub_eye, value=float("nan")),
            text_labels=y,
            reduce="mean",
        )
        pred_mean = pred_mean.nan_to_num(nan=float("-inf")).argmax(dim=1)
        # Permutation baseline: shuffle the class labels of the descriptions.
        permuted_accuracy = []
        for _ in range(args.permutations):
            shuffled = y[torch.randperm(n=n, generator=generator)]
            permuted = class_scores(
                cosine=masked,
                text_labels=shuffled,
                reduce="max",
            )
            permuted_accuracy.append(
                class_metrics(pred=permuted.argmax(dim=1), labels=y)[
                    "balanced_accuracy"
                ]
            )
        permuted_accuracy_t = torch.tensor(data=permuted_accuracy)
        observed = class_metrics(pred=pred, labels=y)
        result["subsets"][subset] = {
            "n": n,
            "own_description_cosine_mean": own.mean().item(),
            "same_class_other_description_cosine_mean": cosine[same & ~sub_eye]
            .mean()
            .item(),
            "other_class_description_cosine_mean": cosine[~same].mean().item(),
            "own_description_rank_mean": (
                1 + (cosine > own[:, None]).sum(dim=1).float()
            )
            .mean()
            .item(),
            "own_description_rank_1_fraction": ((cosine > own[:, None]).sum(dim=1) == 0)
            .float()
            .mean()
            .item(),
            "class_name_own_cosine_mean": name_cosine[index, y].mean().item(),
            "class_name_nearest": class_metrics(pred=name_pred[index], labels=y),
            "description_nearest_max_leave_own_out": observed,
            "description_nearest_mean_leave_own_out": class_metrics(
                pred=pred_mean, labels=y
            ),
            "permutation_balanced_accuracy_mean": permuted_accuracy_t.mean().item(),
            "permutation_balanced_accuracy_p95": permuted_accuracy_t.quantile(
                q=0.95
            ).item(),
            "permutation_p_value": (
                (permuted_accuracy_t >= observed["balanced_accuracy"])
                .float()
                .mean()
                .item()
            ),
        }
    write_json(name="q1", obj=result)


def run_q2(args: argparse.Namespace) -> None:
    model, tokenizer = load_siglip_text()
    classes = json.loads(CLASSES_JSON.read_text())["classes"]
    rows = read_jsonl(path=TRIAL_JSONL)
    sources: dict[str, tuple[list[str], list[int]]] = {
        "trial_descriptions": ([r["text"] for r in rows], [r["label"] for r in rows]),
        "trial_descriptions_images_per_call_1": (
            [r["text"] for r in rows if r["images_per_call"] == 1],
            [r["label"] for r in rows if r["images_per_call"] == 1],
        ),
        "trial_descriptions_images_per_call_10": (
            [r["text"] for r in rows if r["images_per_call"] == 10],
            [r["label"] for r in rows if r["images_per_call"] == 10],
        ),
        "lay": (LAY_DESCRIPTIONS, list(range(NUM_CLASSES))),
    }
    for variant, template in PROMPT_TEMPLATES.items():
        sources[variant] = (
            [template.format(name=c["name"]) for c in classes],
            [c["label"] for c in classes],
        )
    result = {}
    for source, (texts, text_labels) in sources.items():
        features = encode_texts(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
        )
        y = torch.tensor(data=text_labels, dtype=torch.long)
        cosine = features @ features.T
        same = y[:, None] == y[None, :]
        off_diagonal = ~torch.eye(n=len(texts), dtype=torch.bool)
        within = cosine[same & off_diagonal]
        across = cosine[~same]
        # Class centroids of the texts and their pairwise cosine (one text per class: the text).
        centroids = F.normalize(
            input=torch.stack(
                tensors=[features[y == c].mean(dim=0) for c in range(NUM_CLASSES)]
            ),
            dim=-1,
        )
        centroid_cosine = centroids @ centroids.T
        centroid_off = centroid_cosine[~torch.eye(n=NUM_CLASSES, dtype=torch.bool)]
        # Text-text 1-NN class accuracy (leave self out); defined only with >1 text per class.
        nearest = cosine.masked_fill(mask=~off_diagonal, value=float("-inf")).argmax(
            dim=1
        )
        result[source] = {
            "n_texts": len(texts),
            "within_class_cosine_mean": within.mean().item() if len(within) else None,
            "across_class_cosine_mean": across.mean().item(),
            "across_class_cosine_min": across.min().item(),
            "across_class_cosine_max": across.max().item(),
            "centroid_across_class_cosine_mean": centroid_off.mean().item(),
            "nearest_text_same_class_fraction": (
                (y[nearest] == y).float().mean().item() if len(within) else None
            ),
        }
    write_json(name="q2", obj=result)


def run_q3(args: argparse.Namespace) -> None:
    path = cache_path(
        encoder="siglip2",
        split="val",
        max_per_class=0,
    )
    bank = torch.load(f=path, map_location="cpu")
    images = F.normalize(input=bank["features"], dim=-1)
    labels = bank["labels"]
    model, tokenizer = load_siglip_text()
    classes = json.loads(CLASSES_JSON.read_text())["classes"]
    rows = read_jsonl(path=TRIAL_JSONL)

    variants: dict[str, Tensor] = {}
    for variant, template in PROMPT_TEMPLATES.items():
        variants[variant] = encode_texts(
            model=model,
            tokenizer=tokenizer,
            texts=[template.format(name=c["name"]) for c in classes],
        )
    variants["lay"] = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=LAY_DESCRIPTIONS,
    )
    stacked = torch.stack(tensors=list(variants.values()))  # [variants, 7, C]
    class_ids = torch.arange(NUM_CLASSES)
    trial = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=[r["text"] for r in rows],
    )
    trial_labels = torch.tensor(data=[r["label"] for r in rows], dtype=torch.long)

    # Every text source as (scores [images, 7]); class score is the cosine to the one
    # class text, or the max / mean over several class texts.
    sources: dict[str, Tensor] = {
        name: images @ texts.T for name, texts in variants.items()
    }
    sources["ensemble_mean_embedding"] = (
        images @ F.normalize(input=stacked.mean(dim=0), dim=-1).T
    )
    sources["ensemble_max_over_prompts"] = class_scores(
        cosine=images @ stacked.reshape(-1, stacked.shape[-1]).T,
        text_labels=class_ids.repeat(len(variants)),
        reduce="max",
    )
    sources["trial_descriptions_max"] = class_scores(
        cosine=images @ trial.T,
        text_labels=trial_labels,
        reduce="max",
    )
    sources["trial_descriptions_mean"] = class_scores(
        cosine=images @ trial.T,
        text_labels=trial_labels,
        reduce="mean",
    )
    result: dict = {
        "split": "val",
        "n_images": len(labels),
        "embeddings": str(path),
        "lay_descriptions": LAY_DESCRIPTIONS,
        "prompt_templates": PROMPT_TEMPLATES,
        "always_nv_accuracy": 100.0 * (labels == 5).float().mean().item(),
        "sources": {},
    }
    for source, scores in sources.items():
        auroc, per_class_auroc = mean_auroc(scores=scores, labels=labels)
        own = scores[class_ids[None, :] == labels[:, None]]
        result["sources"][source] = {
            **class_metrics(pred=scores.argmax(dim=1), labels=labels),
            "mean_auroc": auroc,
            "auroc": per_class_auroc,
            "own_class_score_mean": own.mean().item(),
            "other_class_score_mean": scores[class_ids[None, :] != labels[:, None]]
            .mean()
            .item(),
            "predicted_counts": torch.bincount(
                input=scores.argmax(dim=1), minlength=NUM_CLASSES
            ).tolist(),
        }
    write_json(name="q3", obj=result)


def run_q4(args: argparse.Namespace) -> None:
    result: dict = {
        "k_nn": "cosine, majority vote, ties broken by summed cosine",
        "linear_probe": (
            f"standardized features, logistic regression, class-weighted cross entropy,"
            f" L2 {args.l2}, full-batch LBFGS {args.lbfgs_iterations} iterations; untuned"
        ),
        "encoders": {},
    }
    for encoder in ENCODERS:
        train_path = cache_path(
            encoder=encoder,
            split="train",
            max_per_class=args.max_per_class,
        )
        val_path = cache_path(
            encoder=encoder,
            split="val",
            max_per_class=0,
        )
        if not (train_path.exists() and val_path.exists()):
            print(f"{encoder}: missing {train_path} or {val_path}, skipping")
            continue
        train = torch.load(f=train_path, map_location="cpu")
        val = torch.load(f=val_path, map_location="cpu")
        x_train = F.normalize(input=train["features"], dim=-1)
        x_val = F.normalize(input=val["features"], dim=-1)
        y_train = train["labels"]
        y_val = val["labels"]
        cosine = x_val @ x_train.T
        entry: dict = {
            "model": train["model"],
            "n_train": len(y_train),
            "n_val": len(y_val),
            "train_max_per_class": train["max_per_class"],
            "embed_seconds": {"train": train["seconds"], "val": val["seconds"]},
        }
        for k in (5, 20):
            top, neighbors = cosine.topk(k=k, dim=1)
            votes = F.one_hot(input=y_train[neighbors], num_classes=NUM_CLASSES).float()
            # Summed cosine <= k <= 20, so 1e-3 * it only breaks ties between equal counts.
            score = votes.sum(dim=1) + 1e-3 * (votes * top[:, :, None]).sum(dim=1)
            entry[f"knn_{k}"] = class_metrics(pred=score.argmax(dim=1), labels=y_val)
        centroids = F.normalize(
            input=torch.stack(
                tensors=[x_train[y_train == c].mean(dim=0) for c in range(NUM_CLASSES)]
            ),
            dim=-1,
        )
        entry["class_centroid"] = class_metrics(
            pred=(x_val @ centroids.T).argmax(dim=1), labels=y_val
        )
        mean = x_train.mean(dim=0)
        std = x_train.std(dim=0) + 1e-6
        z_train = (x_train - mean) / std
        z_val = (x_val - mean) / std
        start = time.time()
        probe, final_loss = fit_linear_probe(
            features=z_train,
            labels=y_train,
            l2=args.l2,
            iterations=args.lbfgs_iterations,
        )
        with torch.no_grad():
            entry["linear_probe"] = class_metrics(
                pred=probe(z_val).argmax(dim=1), labels=y_val
            )
            entry["linear_probe"]["train_balanced_accuracy"] = class_metrics(
                pred=probe(z_train).argmax(dim=1), labels=y_train
            )["balanced_accuracy"]
        entry["linear_probe"]["final_loss"] = final_loss
        entry["linear_probe"]["seconds"] = time.time() - start
        # Bank-size proxy for the text term (max cosine over the texts of a class): score
        # every val image by the max cosine over m random train images of each class.
        # Images stand in for per-image descriptions; classes with fewer than m train
        # images use all of them.
        generator = torch.Generator().manual_seed(args.seed)
        entry["image_bank_max"] = {}
        for m in BANK_SIZES:
            runs = []
            for _ in range(args.bank_repeats):
                columns = []
                for c in range(NUM_CLASSES):
                    members = (y_train == c).nonzero().squeeze(dim=1)
                    pick = members[
                        torch.randperm(n=len(members), generator=generator)[:m]
                    ]
                    columns.append(cosine[:, pick].max(dim=1).values)
                scores = torch.stack(tensors=columns, dim=1)
                runs.append(
                    [
                        class_metrics(pred=scores.argmax(dim=1), labels=y_val)[
                            "balanced_accuracy"
                        ],
                        mean_auroc(scores=scores, labels=y_val)[0],
                    ]
                )
            runs_t = torch.tensor(data=runs)
            entry["image_bank_max"][str(m)] = {
                "balanced_accuracy_mean": runs_t[:, 0].mean().item(),
                "balanced_accuracy_std": runs_t[:, 0].std().item(),
                "mean_auroc_mean": runs_t[:, 1].mean().item(),
                "mean_auroc_std": runs_t[:, 1].std().item(),
                "repeats": args.bank_repeats,
            }
        result["encoders"][encoder] = entry
        print(
            f"{encoder}: knn20 bal {entry['knn_20']['balanced_accuracy']:.1f},"
            f" probe bal {entry['linear_probe']['balanced_accuracy']:.1f}"
        )
    # Do not overwrite an existing q4.json with an empty result (wrong --max_per_class).
    if not result["encoders"]:
        raise FileNotFoundError(
            f"no encoder has both caches for --max_per_class {args.max_per_class}"
        )
    write_json(name="q4", obj=result)


def run_q5(args: argparse.Namespace) -> None:
    """Zero-shot on val with the stored text feature files, class score = max cosine."""
    path = cache_path(
        encoder="siglip2",
        split="val",
        max_per_class=0,
    )
    val = torch.load(f=path, map_location="cpu")
    images = F.normalize(input=val["features"], dim=-1)
    labels = val["labels"]
    banks = {
        name: torch.load(f=file, map_location="cpu") for name, file in Q5_FILES.items()
    }
    for name, bank in banks.items():
        if bank["model"] != SIGLIP:
            raise ValueError(f"{Q5_FILES[name]} was computed with {bank['model']}")
    # Source: (features [T, C], labels [T]); d concatenates the bank and the descriptions.
    sources: dict[str, tuple[Tensor, Tensor]] = {
        name: (bank["features"], bank["labels"]) for name, bank in banks.items()
    }
    sources["class_bank_plus_descriptions"] = (
        torch.cat(
            tensors=[
                banks["class_bank"]["features"],
                banks["descriptions_pilot"]["features"],
            ]
        ),
        torch.cat(
            tensors=[
                banks["class_bank"]["labels"],
                banks["descriptions_pilot"]["labels"],
            ]
        ),
    )
    scores = {
        name: class_scores(
            cosine=images @ features.T,
            text_labels=text_labels,
            reduce="max",
        )
        for name, (features, text_labels) in sources.items()
    }
    result: dict = {
        "split": "val",
        "n_images": len(labels),
        "embeddings": str(path),
        "files": {name: str(file) for name, file in Q5_FILES.items()},
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "sources": {},
    }
    for name, score in scores.items():
        auroc, per_class_auroc = mean_auroc(scores=score, labels=labels)
        result["sources"][name] = {
            **class_metrics(pred=score.argmax(dim=1), labels=labels),
            "texts_per_class": torch.bincount(
                input=sources[name][1], minlength=NUM_CLASSES
            ).tolist(),
            "mean_auroc": auroc,
            "auroc": per_class_auroc,
            "predicted_counts": torch.bincount(
                input=score.argmax(dim=1), minlength=NUM_CLASSES
            ).tolist(),
        }
    # Self-check: the stored files reproduce the Q3 rows computed from the prompt strings.
    q3 = json.loads((OUT_DIR / "q3.json").read_text())["sources"]
    for name, q3_name in (
        ("class_names", "template"),
        ("class_bank", "ensemble_max_over_prompts"),
    ):
        for key in ("balanced_accuracy", "mean_auroc"):
            if abs(result["sources"][name][key] - q3[q3_name][key]) > 0.05:
                raise RuntimeError(f"{name} {key} differs from q3 {q3_name}")
    # In the combined bank: for the own class of each val image, is the max a description?
    bank_size = len(banks["class_bank"]["labels"])
    combined_features, combined_labels = sources["class_bank_plus_descriptions"]
    cosine = images @ combined_features.T
    own = combined_labels[None, :] == labels[:, None]
    winner = cosine.masked_fill(mask=~own, value=float("-inf")).argmax(dim=1)
    result["combined_own_class_max_is_description"] = (
        100.0 * (winner >= bank_size).float().mean().item()
    )
    # Paired bootstrap over val images: difference to the class bank.
    generator = torch.Generator().manual_seed(args.seed)
    deltas: dict[str, list[list[float]]] = {name: [] for name in scores}
    for _ in range(args.bootstrap):
        index = torch.randint(
            high=len(labels),
            size=(len(labels),),
            generator=generator,
        )
        y = labels[index]
        reference = scores["class_bank"][index]
        base = [
            class_metrics(pred=reference.argmax(dim=1), labels=y)["balanced_accuracy"],
            mean_auroc(scores=reference, labels=y)[0],
        ]
        for name, score in scores.items():
            sample = score[index]
            deltas[name].append(
                [
                    class_metrics(pred=sample.argmax(dim=1), labels=y)[
                        "balanced_accuracy"
                    ]
                    - base[0],
                    mean_auroc(scores=sample, labels=y)[0] - base[1],
                ]
            )
    for name, values in deltas.items():
        values_t = torch.tensor(data=values)
        result["sources"][name]["minus_class_bank_ci95"] = {
            "balanced_accuracy": values_t[:, 0]
            .quantile(q=torch.tensor(data=[0.025, 0.975]))
            .tolist(),
            "mean_auroc": values_t[:, 1]
            .quantile(q=torch.tensor(data=[0.025, 0.975]))
            .tolist(),
        }
    write_json(name="q5", obj=result)


def run_summary(args: argparse.Namespace) -> None:
    short = [c["short_name"] for c in json.loads(CLASSES_JSON.read_text())["classes"]]
    q1 = json.loads((OUT_DIR / "q1.json").read_text())
    q2 = json.loads((OUT_DIR / "q2.json").read_text())
    q3 = json.loads((OUT_DIR / "q3.json").read_text())
    q4_path = OUT_DIR / "q4.json"
    q4 = json.loads(q4_path.read_text()) if q4_path.exists() else {"encoders": {}}
    lines = [
        "# Text and encoder feature probe",
        "",
        (
            "Generated by `scripts/run.sh dermadrift.text_probe summary` from q1-q5.json in this"
            " folder. Percentages unless noted; cosines are raw. Image features: official"
            " extractor, mode cls_grid, location 0, res 224 (SigLIP 2: pooled embedding, the"
            " one the text term uses). Text features: SigLIP 2 text pooler_output, 64 tokens."
        ),
        "",
        "## Q1: trial descriptions vs class names (SigLIP 2, train images)",
        "",
        (
            f"Only {q1['n_images']} images (per class {q1['images_per_class']}). Indicative only."
            " Nearest-description classification leaves the own description out; the class"
            " score is the max cosine over that class's remaining descriptions. The"
            " permutation baseline shuffles description labels"
            f" ({q1['permutations']} shuffles, seed {q1['seed']})."
        ),
        "",
        (
            "| subset | n | cos own desc | cos same-class desc | cos other-class desc"
            " | cos own class name | rank of own desc (mean) | own desc rank 1 | acc / bal acc"
            " by desc (max) | bal acc by desc (mean) | permuted bal acc mean / p95 | p"
            " | acc / bal acc by class name |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for subset, s in q1["subsets"].items():
        d = s["description_nearest_max_leave_own_out"]
        lines.append(
            f"| {subset} | {s['n']} | {s['own_description_cosine_mean']:.3f}"
            f" | {s['same_class_other_description_cosine_mean']:.3f}"
            f" | {s['other_class_description_cosine_mean']:.3f}"
            f" | {s['class_name_own_cosine_mean']:.3f}"
            f" | {s['own_description_rank_mean']:.1f} / {s['n']}"
            f" | {100 * s['own_description_rank_1_fraction']:.0f}"
            f" | {d['accuracy']:.1f} / {d['balanced_accuracy']:.1f}"
            f" | {s['description_nearest_mean_leave_own_out']['balanced_accuracy']:.1f}"
            f" | {s['permutation_balanced_accuracy_mean']:.1f}"
            f" / {s['permutation_balanced_accuracy_p95']:.1f}"
            f" | {s['permutation_p_value']:.2f}"
            f" | {s['class_name_nearest']['accuracy']:.1f}"
            f" / {s['class_name_nearest']['balanced_accuracy']:.1f} |"
        )
    names = q1["class_names"]
    lines += [
        "",
        (
            f"Class names on all {q1['n_images']} images: mean cosine to own class name"
            f" {names['own_cosine_mean']:.3f}, to other class names"
            f" {names['other_cosine_mean']:.3f}."
        ),
        "",
        "## Q2: text-text cosine (SigLIP 2)",
        "",
        (
            "| text source | texts | within class | across class (mean, min-max)"
            " | class centroids across | nearest text same class |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for source, s in q2.items():
        within = (
            f"{s['within_class_cosine_mean']:.3f}"
            if s["within_class_cosine_mean"] is not None
            else "-"
        )
        nearest = (
            f"{100 * s['nearest_text_same_class_fraction']:.0f}"
            if s["nearest_text_same_class_fraction"] is not None
            else "-"
        )
        lines.append(
            f"| {source} | {s['n_texts']} | {within}"
            f" | {s['across_class_cosine_mean']:.3f}"
            f" ({s['across_class_cosine_min']:.3f}-{s['across_class_cosine_max']:.3f})"
            f" | {s['centroid_across_class_cosine_mean']:.3f} | {nearest} |"
        )
    lines += [
        "",
        f"## Q3: SigLIP 2 zero-shot on val ({q3['n_images']} images)",
        "",
        (
            f"Chance balanced accuracy 14.3; always-nv accuracy {q3['always_nv_accuracy']:.1f}."
            " AUROC is one-vs-rest on the class score, mean over 7 classes (50 = no signal);"
            " it is what the text term relies on, since the term only pulls toward its own"
            " class texts. trial_descriptions_* use the 29 trial descriptions as a text bank"
            " (about 4 per class)."
        ),
        "",
        "| text source | acc | bal acc | mean AUROC | "
        + " | ".join(f"recall {name}" for name in short)
        + " | "
        + " | ".join(f"AUROC {name}" for name in short)
        + " | predicted counts |",
        "|---|---|---|---|" + "---|" * (2 * len(short)) + "---|",
    ]
    for source, s in q3["sources"].items():
        lines.append(
            f"| {source} | {s['accuracy']:.1f} | {s['balanced_accuracy']:.1f}"
            f" | {s['mean_auroc']:.1f} | "
            + " | ".join(f"{r:.0f}" for r in s["recall"])
            + " | "
            + " | ".join(f"{a:.0f}" for a in s["auroc"])
            + f" | {s['predicted_counts']} |"
        )
    lines += [
        "",
        "Lay descriptions used (one per class, in label order):",
        "",
        *[f"- {short[c]}: {text}" for c, text in enumerate(q3["lay_descriptions"])],
        "",
        "## Q4: class separability per encoder (val)",
        "",
        (
            f"k-NN: {q4.get('k_nn', '-')}. Linear probe: {q4.get('linear_probe', '-')}."
            " Class centroid: cosine to the normalized mean train feature of each class."
            " Train caps per encoder (0 = all): "
            + ", ".join(
                f"{encoder} {e['train_max_per_class']}"
                for encoder, e in q4["encoders"].items()
            )
            + ". A capped train set is a seeded subsample (CPU embedding of all 7,007"
            " images would take over 15 minutes per encoder), so the k-NN class priors"
            " differ from the full train set."
        ),
        "",
        (
            "| encoder | train images | k-NN 5 acc / bal | k-NN 20 acc / bal"
            " | class centroid acc / bal | linear probe acc / bal | probe train bal"
            " | embed seconds (train, val) |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for encoder, e in q4["encoders"].items():
        cells = [
            f"{e[key]['accuracy']:.1f} / {e[key]['balanced_accuracy']:.1f}"
            for key in ("knn_5", "knn_20", "class_centroid", "linear_probe")
        ]
        lines.append(
            f"| {encoder} | {e['n_train']} | "
            + " | ".join(cells)
            + f" | {e['linear_probe']['train_balanced_accuracy']:.1f}"
            f" | {e['embed_seconds']['train']:.0f}, {e['embed_seconds']['val']:.0f} |"
        )
    lines += [
        "",
        (
            "Bank-size proxy for the text term: each val image is scored per class by the max"
            " cosine over m random train images of that class (images instead of descriptions,"
            " so this is an optimistic stand-in for a description bank). Cells: balanced"
            " accuracy / mean one-vs-rest AUROC, mean over repeats. Classes with fewer than m"
            " train images (in the train cache) use all of them."
        ),
        "",
        "| encoder | " + " | ".join(f"m = {m}" for m in BANK_SIZES) + " |",
        "|---|" + "---|" * len(BANK_SIZES),
    ]
    for encoder, e in q4["encoders"].items():
        lines.append(
            f"| {encoder} | "
            + " | ".join(
                f"{e['image_bank_max'][str(m)]['balanced_accuracy_mean']:.1f}"
                f" / {e['image_bank_max'][str(m)]['mean_auroc_mean']:.1f}"
                for m in BANK_SIZES
            )
            + " |"
        )
    q5_path = OUT_DIR / "q5.json"
    if q5_path.exists():
        q5 = json.loads(q5_path.read_text())
        lines += [
            "",
            f"## Q5: text feature files of the text-term runs, zero-shot on val ({q5['n_images']} images)",
            "",
            (
                "Class score = max cosine over the texts of that class, as in the text term."
                " Files: "
                + ", ".join(f"{name} `{file}`" for name, file in q5["files"].items())
                + ". class_bank_plus_descriptions concatenates the two. The last two columns"
                " are the difference to class_bank with a 95% paired bootstrap interval"
                f" over val images ({q5['bootstrap']} resamples, seed {q5['seed']})."
            ),
            "",
            "| text source | texts per class | acc | bal acc | mean AUROC | "
            + " | ".join(f"AUROC {name}" for name in short)
            + " | predicted counts | bal acc - bank [95% CI] | AUROC - bank [95% CI] |",
            "|---|---|---|---|---|" + "---|" * len(short) + "---|---|---|",
        ]
        for source, s in q5["sources"].items():
            ci = s["minus_class_bank_ci95"]
            lines.append(
                f"| {source} | {s['texts_per_class'][0]} | {s['accuracy']:.1f}"
                f" | {s['balanced_accuracy']:.1f} | {s['mean_auroc']:.1f} | "
                + " | ".join(f"{a:.0f}" for a in s["auroc"])
                + f" | {s['predicted_counts']}"
                f" | {s['balanced_accuracy'] - q5['sources']['class_bank']['balanced_accuracy']:+.1f}"
                f" [{ci['balanced_accuracy'][0]:+.1f}, {ci['balanced_accuracy'][1]:+.1f}]"
                f" | {s['mean_auroc'] - q5['sources']['class_bank']['mean_auroc']:+.1f}"
                f" [{ci['mean_auroc'][0]:+.1f}, {ci['mean_auroc'][1]:+.1f}] |"
            )
        lines += [
            "",
            (
                "In class_bank_plus_descriptions the max over the own class's texts is a"
                f" description for {q5['combined_own_class_max_is_description']:.1f}% of"
                " the val images."
            ),
        ]
    lines += ["", "## Conclusion", ""]
    lines += [f"{i}. {text}" for i, text in enumerate(args.conclusion, start=1)]
    path = OUT_DIR / "summary.md"
    path.write_text(data="\n".join(lines) + "\n")
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    embed = sub.add_parser(name="embed", help="Cache image embeddings of one split.")
    embed.add_argument(
        "--encoder",
        choices=ENCODERS,
        required=True,
    )
    embed.add_argument("--split", choices=("train", "val"), required=True)
    embed.add_argument(
        "--max_per_class",
        type=int,
        default=0,
        help="0 = all images.",
    )
    q1 = sub.add_parser(name="q1", help="Trial descriptions vs class names.")
    q1.add_argument(
        "--permutations",
        type=int,
        default=1000,
    )
    sub.add_parser(name="q2", help="Text-text cosine.")
    sub.add_parser(name="q3", help="Zero-shot on val with class-level prompts.")
    q4 = sub.add_parser(name="q4", help="k-NN and linear probe per encoder.")
    q4.add_argument(
        "--max_per_class",
        type=int,
        default=0,
        help="Train cache to use.",
    )
    q4.add_argument(
        "--l2",
        type=float,
        default=1e-3,
    )
    q4.add_argument(
        "--lbfgs_iterations",
        type=int,
        default=500,
    )
    q4.add_argument(
        "--bank_repeats",
        type=int,
        default=5,
    )
    q5 = sub.add_parser(name="q5", help="Zero-shot on val with the stored text files.")
    q5.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
    )
    summary = sub.add_parser(name="summary", help="Write summary.md.")
    summary.add_argument(
        "--conclusion",
        action="append",
        default=[],
    )
    for p in (embed, q1, sub.choices["q2"], sub.choices["q3"], q4, q5, summary):
        p.add_argument(
            "--batch_size",
            type=int,
            default=32,
        )
        p.add_argument(
            "--seed",
            type=int,
            default=0,
        )
        p.add_argument("--threads", type=int, default=8, help="CPU threads (budget 8).")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    {
        "embed": run_embed,
        "q1": run_q1,
        "q2": run_q2,
        "q3": run_q3,
        "q4": run_q4,
        "q5": run_q5,
        "summary": run_summary,
    }[args.command](args)


if __name__ == "__main__":
    main()
