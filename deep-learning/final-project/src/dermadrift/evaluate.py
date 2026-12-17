"""Train a classifier from scratch on a set of images and evaluate it on DermaMNIST.

The recipe is the official hard-label evaluation (src/evaluation/train_dc.py):
ResNet-18 with instance norm, SGD lr 0.01 / momentum 0.9 / weight decay 5e-4,
learning rate times 0.2 at 2/3 and 5/6 of the epochs, batch 64, CutMix,
transform_imagenet(224), epochs from ipc_epoch. Model, augmentation, data
loader and training loop are imported from the official code.

What differs from train_dc: DermaMNIST classes, unequal class counts allowed
(then --epochs is required), metrics from the confusion matrix on the val and
test splits (accuracy, balanced accuracy, per-class recall), several seeds in
one process, and a clean exit without os._exit.

Outputs (metrics in percent):
    outputs/eval/<name>/seed<k>.json   config, timing and metrics of one seed
    outputs/eval/<name>/summary.json   mean and standard deviation over seeds

A seed whose JSON already exists is skipped.

Run from the project root:
    scripts/gpu.sh scripts/run.sh dermadrift.evaluate \
        --train_dir outputs/dermamnist/<run> --name dermamnist/<run>
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from src.evaluation.dc_utils import (
    IMG_EXTENSIONS,
    ImageFolder,
    MultiEpochsDataLoader,
    ResNet,
    transform_imagenet,
)
from src.evaluation.train_dc import ipc_epoch, train_epoch
from torch import nn, optim

OUT_ROOT = Path("outputs/eval")
# Official hard-label recipe (train_dc.main).
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
BATCH_SIZE = 64
GAMMA = 0.2
MIX_P = 1.0
BETA = 1.0
IMAGE_SIZE = 224
# Training sets up to this size are decoded once and kept in RAM, as in the
# official code. Larger sets (the full training set) are read from disk: the
# default start method on Python 3.14 is forkserver, which would pickle the
# whole in-RAM dataset into every worker process.
RAM_CACHE_MAX_IMAGES = 1000


def metrics_from_confusion(confusion: np.ndarray, class_names: list[str]) -> dict:
    """Accuracy, balanced accuracy and per-class recall (percent) of a
    confusion matrix whose rows are true classes and columns predictions."""
    per_class = confusion.sum(axis=1)
    assert (per_class > 0).all(), f"class without images: {per_class.tolist()}"
    recall = 100.0 * np.diag(v=confusion) / per_class
    return {
        "images": int(confusion.sum()),
        "accuracy": float(100.0 * np.trace(a=confusion) / confusion.sum()),
        "balanced_accuracy": float(recall.mean()),
        "recall": {
            name: float(r)
            for name, r in zip(
                class_names,
                recall,
                strict=True,
            )
        },
        "confusion_matrix": confusion.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--train_dir",
        required=True,
        help="ImageFolder with one folder per class (distilled, random or full).",
    )
    parser.add_argument(
        "--data_root",
        default="data/dermamnist",
        help="Holds classes.json and the val and test splits.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Results go to outputs/eval/<name>/, e.g. dermamnist/random_ipc10_s0.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Default ipc_epoch(images per class); required when class counts differ.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "[eval] CUDA is required (official train_epoch moves batches to cuda)"
        )

    data_root = Path(args.data_root)
    class_info = json.loads(s=(data_root / "classes.json").read_text())["classes"]
    class_names = [c["short_name"] for c in class_info]
    num_classes = len(class_names)
    out_dir = OUT_ROOT / args.name

    # Classes are matched by sorted folder order: 0000..0006 in a distilled or
    # random set, 0_akiec..6_vasc in the real splits.
    train_tf, test_tf = transform_imagenet(size=IMAGE_SIZE)
    train_folders = sorted(p.name for p in Path(args.train_dir).iterdir() if p.is_dir())
    if len(train_folders) != num_classes:
        raise SystemExit(
            f"[eval] {args.train_dir}: expected {num_classes} class folders, found {train_folders}"
        )
    train_counts = [
        sum(
            1
            for f in (Path(args.train_dir) / folder).iterdir()
            if f.suffix.lower() in IMG_EXTENSIONS
        )
        for folder in train_folders
    ]
    if min(train_counts) == 0:
        raise SystemExit(
            f"[eval] {args.train_dir}: empty class folder, counts {train_counts}"
        )
    if len(set(train_counts)) == 1:
        epochs = args.epochs or ipc_epoch(ipc=train_counts[0])
    elif args.epochs is None:
        raise SystemExit(f"[eval] class counts differ ({train_counts}): pass --epochs")
    else:
        epochs = args.epochs
    milestones = [2 * epochs // 3, 5 * epochs // 6]
    load_memory = sum(train_counts) <= RAM_CACHE_MAX_IMAGES

    selection_path = Path(args.train_dir) / "selection.json"
    selection = None
    if selection_path.exists():
        selection_record = json.loads(s=selection_path.read_text())
        selection = {"seed": selection_record["seed"], "ipc": selection_record["ipc"]}

    config = {
        "train_dir": args.train_dir,
        "data_root": args.data_root,
        "epochs": epochs,
        "workers": args.workers,
        "model": "ResNet-18, instance norm, from scratch",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "optimizer": {
            "name": "SGD",
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
        },
        "lr_schedule": {"milestones": milestones, "gamma": GAMMA},
        "cutmix": {"p": MIX_P, "beta": BETA},
        "load_memory": load_memory,
        "reported_model": "final epoch",
    }
    print(
        f"[eval] train={args.train_dir} counts={train_counts} epochs={epochs} "
        f"milestones={milestones} seeds={args.seeds} out={out_dir}",
        flush=True,
    )

    seed_paths = {seed: out_dir / f"seed{seed}.json" for seed in args.seeds}
    for seed, path in seed_paths.items():
        if path.exists():
            done = json.loads(s=path.read_text())
            if (
                done["config"]["train_dir"] != args.train_dir
                or done["epochs"] != epochs
            ):
                raise SystemExit(
                    f"[eval] {path} was made with train_dir={done['config']['train_dir']} "
                    f"epochs={done['epochs']}, not {args.train_dir} epochs={epochs}"
                )
    todo = [seed for seed, path in seed_paths.items() if not path.exists()]
    skipped = [seed for seed in args.seeds if seed not in todo]
    if skipped:
        print(f"[eval] seeds with results already, skipped: {skipped}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    if todo:
        load_start = time.time()
        train_set = ImageFolder(
            root=args.train_dir,
            transform=train_tf,
            load_memory=load_memory,
            ipc=-1,
        )
        eval_sets = {
            split: ImageFolder(
                root=str(data_root / split),
                transform=test_tf,
                load_memory=False,
                ipc=-1,
            )
            for split in ("val", "test")
        }
        assert (
            np.bincount(train_set.targets, minlength=num_classes).tolist()
            == train_counts
        )
        for split, dataset in eval_sets.items():
            if len(dataset.classes) != num_classes:
                raise SystemExit(
                    f"[eval] {data_root / split}: {len(dataset.classes)} class folders"
                )
        load_seconds = time.time() - load_start
        print(
            f"[eval] loaded {len(train_set)} training images in {load_seconds:.1f}s",
            flush=True,
        )

    for seed in todo:
        seed_start = time.time()
        # Order as in train_dc.main: seed, build the loader, build the model.
        # train_dc also builds a persistent val loader before the model, whose
        # iterator draws from the torch RNG, so the same seed gives a different
        # (equally random) initialization than train_dc. The loader is rebuilt
        # per seed because its workers draw their RNG seeds when it is created,
        # so a resumed seed equals a full-run seed.
        random.seed(a=seed)
        np.random.seed(seed=seed)
        torch.manual_seed(seed=seed)
        train_loader = MultiEpochsDataLoader(
            dataset=train_set,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            pin_memory=True,
        )
        model = ResNet(num_classes=num_classes, norm_type="instance").cuda()
        criterion = nn.CrossEntropyLoss().cuda()
        optimizer = optim.SGD(
            params=model.parameters(),
            lr=LR,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
        )
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer,
            milestones=milestones,
            gamma=GAMMA,
        )
        # train_epoch reads these fields; val_every only sets how often it logs.
        train_args = argparse.Namespace(
            epochs=epochs,
            val_every=max(1, epochs // 100),
            mix_p=MIX_P,
            beta=BETA,
        )

        train_start = time.time()
        first_epoch_seconds = 0.0
        for epoch in range(1, epochs + 1):
            train_epoch(
                args=train_args,
                train_loader=train_loader,
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                epoch=epoch,
            )
            scheduler.step()
            if epoch == 1:
                first_epoch_seconds = time.time() - train_start
            if epoch % train_args.val_every == 0:
                print(
                    f"[eval] seed {seed} epoch {epoch}/{epochs} {time.time() - train_start:.0f}s",
                    flush=True,
                )
        train_seconds = time.time() - train_start
        # The official loader never stops its workers (the sampler repeats
        # forever) and train_dc ends with os._exit(0). Stop them here so the
        # next seed starts clean and the process exits normally.
        if args.workers > 0:
            train_loader.iterator._shutdown_workers()
        del train_loader

        results = {}
        eval_seconds = {}
        model.eval()
        for split, dataset in eval_sets.items():
            eval_start = time.time()
            loader = torch.utils.data.DataLoader(
                dataset=dataset,
                batch_size=BATCH_SIZE // 2,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=True,
            )
            confusion = torch.zeros(size=(num_classes, num_classes), dtype=torch.int64)
            with torch.no_grad():
                for images, targets in loader:
                    predictions = (
                        model(images.cuda(non_blocking=True)).argmax(dim=1).cpu()
                    )
                    confusion += torch.bincount(
                        input=targets * num_classes + predictions,
                        minlength=num_classes * num_classes,
                    ).reshape(shape=(num_classes, num_classes))
            expected = [c["counts"][split] for c in class_info]
            if confusion.sum(dim=1).tolist() != expected:
                raise SystemExit(
                    f"[eval] {split} class counts {confusion.sum(dim=1).tolist()} != {expected}"
                )
            results[split] = metrics_from_confusion(
                confusion=confusion.numpy(), class_names=class_names
            )
            eval_seconds[split] = time.time() - eval_start
            print(
                f"[eval] seed {seed} {split}: accuracy {results[split]['accuracy']:.2f} "
                f"balanced accuracy {results[split]['balanced_accuracy']:.2f} "
                f"({eval_seconds[split]:.1f}s)",
                flush=True,
            )

        record = {
            "name": args.name,
            "seed": seed,
            "epochs": epochs,
            "config": config,
            "selection": selection,
            "train_images": sum(train_counts),
            "train_images_per_class": dict(
                zip(
                    class_names,
                    train_counts,
                    strict=True,
                )
            ),
            "unit": "percent",
            "seconds": {
                "load_images": load_seconds,
                "first_epoch": first_epoch_seconds,
                "mean_epoch_after_first": (
                    (train_seconds - first_epoch_seconds) / (epochs - 1)
                    if epochs > 1
                    else None
                ),
                "train": train_seconds,
                "eval_val": eval_seconds["val"],
                "eval_test": eval_seconds["test"],
                "wall": time.time() - seed_start,
            },
            "val": results["val"],
            "test": results["test"],
        }
        tmp_path = seed_paths[seed].with_suffix(suffix=".json.tmp")
        tmp_path.write_text(data=json.dumps(obj=record, indent=2))
        os.replace(src=tmp_path, dst=seed_paths[seed])
        print(f"[eval] wrote {seed_paths[seed]}", flush=True)
        del model, optimizer
        torch.cuda.empty_cache()

    # Summary over the requested seeds, read back from disk so that resumed
    # seeds count the same as fresh ones. Sample std (ddof 1); none for 1 seed.
    records = [json.loads(s=path.read_text()) for path in seed_paths.values()]
    ddof = 1
    summary = {
        "name": args.name,
        "seeds": args.seeds,
        "num_seeds": len(records),
        "std_ddof": ddof,
        "epochs": epochs,
        "config": config,
        "selection": selection,
        "train_images": records[0]["train_images"],
        "train_images_per_class": records[0]["train_images_per_class"],
        "unit": "percent",
        "wall_seconds_mean": float(np.mean(a=[r["seconds"]["wall"] for r in records])),
    }
    for split in ("val", "test"):
        values = {
            "accuracy": [r[split]["accuracy"] for r in records],
            "balanced_accuracy": [r[split]["balanced_accuracy"] for r in records],
        }
        values.update(
            {
                f"recall/{name}": [r[split]["recall"][name] for r in records]
                for name in class_names
            }
        )
        summary[split] = {
            key: {
                "mean": float(np.mean(a=v)),
                "std": float(np.std(a=v, ddof=ddof)) if len(v) > ddof else None,
                "values": v,
            }
            for key, v in values.items()
        }
    summary_path = out_dir / "summary.json"
    tmp_path = summary_path.with_suffix(suffix=".json.tmp")
    tmp_path.write_text(data=json.dumps(obj=summary, indent=2))
    os.replace(src=tmp_path, dst=summary_path)
    test = summary["test"]["balanced_accuracy"]
    std_text = "n/a" if test["std"] is None else f"{test['std']:.2f}"
    print(
        f"[eval] test balanced accuracy {test['mean']:.2f} ± {std_text} over {len(records)} seeds",
        flush=True,
    )
    print(f"[eval] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
