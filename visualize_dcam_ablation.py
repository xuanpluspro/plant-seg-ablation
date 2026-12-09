"""Rank test images by full-minus-no-DCAM mIoU and export the top cases.

Example:
  python visualize_dcam_ablation.py --data-path /path/to/VOC \
    --full-weights run/full_seed11/best.pth \
    --without-dcam-weights run/msca_drcf_seed11/best.pth \
    --output run/dcam_comparison --top-k 5
"""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory


def per_image_miou(prediction, target, classes):
    """Include background; omit classes with zero union in this image."""
    import numpy as np

    matrix = np.bincount(
        target.ravel().astype(np.int64) * classes + prediction.ravel(),
        minlength=classes * classes,
    ).reshape(classes, classes)
    intersection = matrix.diagonal()
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - intersection
    present = union > 0
    return float((intersection[present] / union[present]).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", required=True, type=Path)
    p.add_argument("--full-weights", required=True, type=Path)
    p.add_argument("--without-dcam-weights", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--scores-only", action="store_true", help="Skip all image exports")
    p.add_argument("--level", type=int, choices=(0, 1, 2), default=0)
    args = p.parse_args()
    if args.top_k < 1:
        p.error("--top-k must be positive")

    import torch
    from PIL import Image
    from utils.dataloader_medical import PlantVOCDataset, decode_mask, validate_splits, voc_root
    from utils.feature_heatmaps import default_palette, indexed_mask
    from utils.runtime import load_model, resolve_device
    from visualize_dcam import main as render, parser as render_parser

    device = resolve_device(args.device)
    if device.type != "cuda":
        p.error("CUDA is required")
    torch.cuda.set_device(device)
    root = voc_root(args.data_path).resolve()
    splits = validate_splits(root)
    if "test" not in splits:
        p.error("A registered test split is required")
    dataset = None
    data_config = None
    model_config = None

    def open_variant(weights, dcam):
        nonlocal dataset, data_config, model_config
        model, checkpoint = load_model(weights, device)
        config = checkpoint["model_config"]
        switches = tuple(config.get(f"use_{name}") for name in ("msca", "drcf", "dcam"))
        if switches != (True, True, dcam):
            raise ValueError(f"Wrong ablation variant in {weights}: {switches}")
        if checkpoint["splits"] != splits:
            raise ValueError(f"Dataset splits differ from checkpoint: {weights}")
        model_settings = {k: v for k, v in config.items() if k != "use_dcam"}
        settings = dict(checkpoint.get("data_config", {}))
        settings.setdefault("num_classes", config["num_classes"])
        settings.setdefault("mask_encoding", "binary255")
        if settings["num_classes"] != config["num_classes"]:
            raise ValueError(f"Model and dataset class counts differ: {weights}")
        if dataset is None:
            data_config, model_config = settings, model_settings
            dataset = PlantVOCDataset(root, "test", **settings)
        elif settings != data_config or model_settings != model_config:
            raise ValueError("Checkpoints must share model and dataset settings except DCAM")
        return model

    @torch.inference_mode()
    def predict(model, index):
        image, target, _ = dataset[index]
        prediction = model(image[None].to(device)).argmax(1)[0].cpu().numpy()
        return prediction, target.numpy()

    def score(weights, dcam):
        model = open_variant(weights, dcam)
        results = []
        for i in range(len(dataset)):
            prediction, target = predict(model, i)
            results.append(per_image_miou(prediction, target, data_config["num_classes"]))
        return results

    out = args.output.resolve()
    if out == root or root in out.parents or out in root.parents:
        p.error("Output and dataset must be in separate directories")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Use a new or empty output directory")
    print("Scoring full on the test split...", flush=True)
    full = score(args.full_weights, True)
    print("Scoring msca_drcf on the test split...", flush=True)
    without = score(args.without_dcam_weights, False)
    ranked = sorted(range(len(dataset)),
                    key=lambda i: (-(full[i] - without[i]), dataset.ids[i]))
    selected = ranked[:args.top_k]
    columns = ("rank", "sample_id", "full_miou", "without_dcam_miou", "delta_miou")
    for filename, indices in (("scores.csv", ranked), ("selected.csv", selected)):
        with (out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for rank, i in enumerate(indices, 1):
                writer.writerow((rank, dataset.ids[i], full[i], without[i], full[i] - without[i]))

    if args.scores_only:
        return

    print(f"Exporting {len(selected)} ranked test samples...", flush=True)
    figures = out / "figures"
    with TemporaryDirectory(prefix="dcam-selected-") as temp:
        inputs, masks = Path(temp) / "images", Path(temp) / "masks"
        inputs.mkdir()
        masks.mkdir()
        for rank, i in enumerate(selected, 1):
            image, mask = dataset.pairs[i]
            stem = f"{rank:03d}"
            (inputs / f"{stem}{image.suffix}").symlink_to(image.resolve())
            classes = data_config["num_classes"]
            encoding = data_config["mask_encoding"]
            labels = decode_mask(mask, classes, encoding)
            palette = default_palette(classes)
            with Image.open(mask) as gt:
                if gt.mode == "P" and (encoding == "index" or
                        (encoding == "auto" and (classes != 2 or gt.getextrema()[1] != 255))):
                    palette = gt.getpalette() or palette
            indexed_mask(labels, palette).save(masks / f"{stem}.png")
        render(render_parser().parse_args([
            "--weights", str(args.full_weights), "--input", str(inputs),
            "--gt-dir", str(masks), "--output", str(figures),
            "--mask-encoding", "index",
            "--device", str(device), "--level", str(args.level),
        ]))

    model = open_variant(args.without_dcam_weights, False)
    for rank, i in enumerate(selected, 1):
        directory = figures / "images" / f"{rank:03d}"
        with Image.open(directory / "prediction.png") as image:
            palette = image.getpalette()
        prediction, _ = predict(model, i)
        indexed_mask(prediction, palette).save(directory / "without_dcam_prediction.png")
        (directory / "prediction.png").rename(directory / "full_prediction.png")
    print(f"Saved scores and selected figures to {out}")


if __name__ == "__main__":
    main()
