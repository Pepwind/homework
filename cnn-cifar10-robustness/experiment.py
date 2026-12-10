"""Train and evaluate four CNN augmentation strategies on local CIFAR-10."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import __version__ as torchvision_version
from torchvision.datasets import CIFAR10


GROUPS = ("A", "B", "C", "D")
SEEDS = (17, 29, 43)
LEVELS = {
    "noise": (0.04, 0.08, 0.12),
    "gaussian_blur": (0.6, 1.0, 1.4),
    "motion_blur": (3, 5, 7),
    "low_light": (0.80, 0.60, 0.40),
}
SEEN = ("noise", "gaussian_blur")
UNSEEN = ("motion_blur", "low_light")
CASES = (("clean", 0),) + tuple(
    (kind, level) for kind in LEVELS for level in range(1, 4)
)
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0005


class SmallCNN(nn.Sequential):
    def __init__(self):
        layers = []
        for input_channels, output_channels in ((3, 32), (32, 64), (64, 128)):
            layers.extend(
                (
                    nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
        layers.extend((nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(512, 10)))
        super().__init__(*layers)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def case_key(kind, level):
    return kind if level == 0 else f"{kind}_{level}"


def degrade(images, kind, level, random):
    """Transform float NCHW RGB images in [0, 1] before normalization."""
    if kind == "clean":
        return images
    value = LEVELS[kind][level - 1]
    if kind == "noise":
        noise = torch.randn(images.shape, device=images.device, generator=random)
        return (images + value * noise).clamp_(0, 1)
    if kind == "low_light":
        return images * value
    if kind == "motion_blur":
        kernel = images.new_full((3, 1, 1, value), 1 / value)
        radius = value // 2
        return F.conv2d(F.pad(images, (radius, radius, 0, 0), mode="reflect"), kernel, groups=3)
    offsets = torch.arange(-3, 4, dtype=images.dtype, device=images.device)
    weights = torch.exp(-offsets.square() / (2 * value**2))
    weights = weights / weights.sum()
    kernel = torch.outer(weights, weights).reshape(1, 1, 7, 7).expand(3, 1, 7, 7)
    return F.conv2d(F.pad(images, (3, 3, 3, 3), mode="reflect"), kernel, groups=3)


def geometry(images, random):
    count = len(images)
    device = images.device
    padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1)
    axis = torch.arange(32, device=device)
    y = torch.randint(9, (count, 1, 1), device=device, generator=random)
    x = torch.randint(9, (count, 1, 1), device=device, generator=random)
    flip = torch.rand((count, 1, 1), device=device, generator=random) < 0.5
    cols = torch.where(flip, 31 - axis, axis) + x
    rows = axis.view(1, 32, 1) + y
    index = torch.arange(count, device=device).view(-1, 1, 1)
    return padded[index, rows, cols].permute(0, 3, 1, 2)


def training_images(images, group, geometric_rng, degradation_rng, level_rng):
    images = geometry(images, geometric_rng).float().mul_(1 / 255)
    if group == "A":
        return images
    count = len(images) // 2
    indices = torch.randperm(len(images), device=images.device, generator=degradation_rng)
    selected = indices[:count]
    level = int(level_rng.integers(1, 4))
    if group == "D":
        noise, blur = selected.tensor_split(2)
        images[noise] = degrade(images[noise], "noise", level, degradation_rng)
        if blur.numel():
            images[blur] = degrade(images[blur], "gaussian_blur", level, degradation_rng)
    else:
        kind = "noise" if group == "B" else "gaussian_blur"
        images[selected] = degrade(images[selected], kind, level, degradation_rng)
    return images


def eval_images(raw, kind, level, random):
    images = raw.permute(0, 3, 1, 2).float().mul_(1 / 255)
    return degrade(images, kind, level, random)


def normalized(images, mean, std):
    return ((images - mean) / std).contiguous(memory_format=torch.channels_last)


def amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


@torch.inference_mode()
def predict(model, images, mean, std, batch_size, kind="clean", level=0):
    model.eval()
    random = generator(images.device, 23010 + level)
    chunks = []
    for raw in images.split(batch_size):
        inputs = normalized(eval_images(raw, kind, level, random), mean, std)
        with amp(images.device):
            chunks.append(model(inputs).argmax(1))
    return torch.cat(chunks).cpu().numpy().astype(np.int64)


def read_data(root, device, train_size, test_limit):
    train = CIFAR10(root, train=True, download=False)
    test = CIFAR10(root, train=False, download=False)
    if train_size == 49000:
        train_indices = slice(0, 49000)
        validation_indices = slice(49000, 50000)
    else:
        train_indices = slice(0, train_size)
        validation_indices = slice(49000, 49000 + min(train_size, 1000))
    images = torch.as_tensor(train.data[train_indices], device=device)
    labels = torch.as_tensor(train.targets[train_indices], device=device)
    validation = torch.as_tensor(train.data[validation_indices], device=device)
    truth = np.asarray(train.targets[validation_indices], dtype=np.int64)
    test_images = torch.as_tensor(test.data[:test_limit], device=device)
    test_truth = np.asarray(test.targets[:test_limit], dtype=np.int64)
    # Calculate pixel moments only on the training split, in chunks.
    sums = torch.zeros(3, device=device)
    squares = torch.zeros(3, device=device)
    for raw in images.split(1024):
        pixels = raw.float().mul_(1 / 255)
        sums += pixels.sum(dim=(0, 1, 2))
        squares += pixels.square().sum(dim=(0, 1, 2))
    pixel_count = len(images) * 32 * 32
    mean = sums / pixel_count
    std = (squares / pixel_count - mean.square()).sqrt()
    return (
        images, labels, validation, truth, test_images, test_truth,
        mean.reshape(1, 3, 1, 1), std.reshape(1, 3, 1, 1), test.classes,
    )


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def train_run(args, group, seed, data, output):
    images, labels, validation, val_truth, test, test_truth, mean, std, _ = data
    device = images.device
    torch.manual_seed(seed)
    order_rng = generator(device, seed + 1000)
    geometric_rng = generator(device, seed + 2000)
    degradation_rng = generator(device, seed + 3000)
    level_rng = np.random.default_rng(seed + 4000)
    model = SmallCNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_state = None
    best_accuracy = -1.0
    best_epoch = 0
    run_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        order = torch.randperm(len(images), device=device, generator=order_rng)
        for indices in order.split(args.batch_size):
            inputs = training_images(images[indices], group, geometric_rng, degradation_rng, level_rng)
            inputs = normalized(inputs, mean, std)
            targets = labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                scores = model(inputs)
                loss = F.cross_entropy(scores, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses += loss.detach() * len(indices)
            correct += (scores.detach().argmax(1) == targets).sum()
        validation_prediction = predict(model, validation, mean, std, args.batch_size)
        validation_accuracy = float(np.mean(validation_prediction == val_truth) * 100)
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": losses.item() / len(images),
            "train_accuracy": correct.item() * 100 / len(images),
            "val_accuracy": validation_accuracy,
            "elapsed_seconds": time.perf_counter() - run_start,
        }
        history.append(record)
        write_json(output / "history.json", history)
        print(
            f"{group}/{seed} epoch {epoch:02}/{args.epochs:02} "
            f"loss={record['train_loss']:.4f} val={validation_accuracy:.2f}% "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )
        schedule.step()
    model.load_state_dict(best_state)
    training_seconds = time.perf_counter() - run_start
    predictions = {}
    scores = {}
    for kind, level in CASES:
        key = case_key(kind, level)
        predictions[key] = predict(model, test, mean, std, args.batch_size, kind, level)
        scores[key] = float(np.mean(predictions[key] == test_truth) * 100)
    for name, kinds in (("seen_mean", SEEN), ("unseen_mean", UNSEEN)):
        scores[name] = float(np.mean([scores[case_key(kind, level)] for kind in kinds for level in (1, 2, 3)]))
    torch.save(best_state, output / "model.pt")
    np.savez_compressed(output / "predictions.npz", labels=test_truth, **predictions)
    write_json(
        output / "metrics.json",
        {
            "group": group, "seed": seed, "best_epoch": best_epoch,
            "best_val_accuracy": best_accuracy, "scores": scores,
            "training_seconds": training_seconds, "total_seconds": time.perf_counter() - run_start,
        },
    )
    print(
        f"{group}/{seed} DONE clean={scores['clean']:.2f}% "
        f"seen={scores['seen_mean']:.2f}% unseen={scores['unseen_mean']:.2f}%",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory containing cifar-10-batches-py")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--train-size", type=int, default=49000, help="smaller values are for smoke checks")
    parser.add_argument("--test-limit", type=int, default=10000, help="smaller values are for smoke checks")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 4 or not 4 <= args.train_size <= 49000 or not 1 <= args.test_limit <= 10000:
        parser.error("use positive epochs, batch size >= 4, train size 4..49000 and test limit 1..10000")
    if args.train_size % args.batch_size == 1:
        parser.error("choose a batch size that avoids a final singleton training batch")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Activate the CS231N CUDA environment or select --device cpu.")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
    data = read_data(args.data, device, args.train_size, args.test_limit)
    config = {
        "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pytorch": torch.__version__,
        "torchvision": torchvision_version,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "precision": "CUDA AMP float16" if device.type == "cuda" else "float32",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "train_size": len(data[0]),
        "validation_size": len(data[2]),
        "test_size": len(data[4]),
        "mean": data[6].flatten().tolist(),
        "std": data[7].flatten().tolist(),
        "classes": data[8],
        "levels": {kind: list(levels) for kind, levels in LEVELS.items()},
        "parameters": sum(p.numel() for p in SmallCNN().parameters()),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        parser.error("output already holds a different protocol or runtime. Use a new output directory.")
    write_json(manifest, config)
    print(f"{config['device']} | train={len(data[0])} val={len(data[2])} test={len(data[4])}", flush=True)
    for group in args.groups:
        for seed in args.seeds:
            output = args.out / f"{group}-{seed}"
            output.mkdir(exist_ok=True)
            if (output / "metrics.json").exists():
                print(f"{group}/{seed} already complete", flush=True)
                continue
            train_run(args, group, seed, data, output)


if __name__ == "__main__":
    main()
