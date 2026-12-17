"""Evaluate an expert-count checkpoint on the complete 70 m frequency test sets.

Example:
    python generate.py \
  --run_dir example \
  --device cuda:1 \
  --bands 70-28


"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from transformer.mingpt import MoE


BANDS = (("70-1.6", 0, 1.6), ("70-15", 1, 15.0), ("70-28", 2, 28.0))
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_num_experts(model, num_experts):
    """Match the expert modules constructed by the training entry point."""
    if num_experts == 5:
        return
    gpt = model.transformer
    for block in gpt.blocks:
        block.moe = MoE(
            d_model=gpt.config.n_embd,
            num_experts=num_experts,
            hidden_dim=4 * gpt.config.n_embd,
            dropout=gpt.config.resid_pdrop,
        )


def load_test_dataloaders(data_root, image_size, selected_bands):
    from dataloader.RGB2PL import RGB2PLDataset
    from torchvision import transforms

    rgb_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    pl_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    loaders = {}
    for band, freq_id, freq_value in BANDS:
        if band not in selected_bands:
            continue
        rgb_dir = Path(data_root) / band / "test" / "RGB"
        pl_dir = Path(data_root) / band / "test" / "pl"
        if not rgb_dir.is_dir() or not pl_dir.is_dir():
            raise FileNotFoundError("Missing test directory: {} or {}".format(rgb_dir, pl_dir))
        rgb_names = {p.name for p in rgb_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        pl_names = {p.name for p in pl_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        if not rgb_names or rgb_names != pl_names:
            raise ValueError("RGB/pl filenames differ or are empty for {}".format(band))
        dataset = RGB2PLDataset(
            data_dir=str(rgb_dir), data_dir2=str(pl_dir),
            transform=rgb_transform, transform2=pl_transform,
            freq_id=freq_id, freq_value=freq_value,
        )
        if len(dataset) != len(rgb_names):
            raise ValueError("Test dataset length mismatch for {}".format(band))
        loaders[band] = DataLoader(dataset, batch_size=1, shuffle=False,
                                   num_workers=0, pin_memory=False)
        print("{}: {} test samples".format(band, len(dataset)))
    return loaders


def load_models(run_dir, run_config, device):
    from transformer import VQGANTransformer
    from vqgan import VQGAN

    architecture = run_config["config"]["architecture"]
    num_experts = int(run_config["experts"])
    seed = int(run_config["seed"])
    checkpoint_dir = run_dir / "checkpoints" / "example"
    checkpoints = {
        name: checkpoint_dir / "{}_experts_{}.pt".format(name, num_experts)
        for name in ("vqgan_pl", "vqgan_rgb", "transformer")
    }
    for checkpoint in checkpoints.values():
        if not checkpoint.is_file():
            raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint))

    vqgan_rgb = VQGAN(**architecture["vqgan_RGB"])
    vqgan_pl = VQGAN(**architecture["vqgan_pl"])
    vqgan_rgb.load_state_dict(torch.load(str(checkpoints["vqgan_rgb"]), map_location="cpu"))
    vqgan_pl.load_state_dict(torch.load(str(checkpoints["vqgan_pl"]), map_location="cpu"))
    transformer = VQGANTransformer(
        vqgan=vqgan_pl,
        vqgan2=vqgan_rgb,
        **architecture["transformer"],
        device=str(device),
        freq_input=int(run_config.get("fc_input", 28)),
    )
    set_num_experts(transformer, num_experts)
    transformer.load_state_dict(torch.load(str(checkpoints["transformer"]), map_location="cpu"))
    transformer.to(device).eval()
    # The original forward samples an unused corruption mask. Keep evaluation
    # deterministic while preserving the same logits and decoding path.
    transformer.pkeep = 1.0
    print("Loaded {} expert(s) from {}".format(num_experts, checkpoint_dir))
    return transformer


def evaluate(model, loaders, device, run_dir, num_experts, seed, save_images):
    summary = []
    per_image = []
    with torch.inference_mode():
        for band, loader in loaders.items():
            error_sum = 0.0
            target_sum = 0.0
            nmse_sum = 0.0
            image_dir = run_dir / "generated_test" / band
            if save_images:
                image_dir.mkdir(parents=True, exist_ok=True)
            for index, (rgb, pl, freq_id, freq_value) in enumerate(loader):
                rgb = rgb.to(device)
                pl = pl.to(device)
                freq_id = freq_id.to(device)
                freq_value = freq_value.to(device)
                logits, _ = model(pl, rgb, freq_id=freq_id, freq_value=freq_value)
                prediction = model.z_to_image(logits.argmax(dim=-1))
                if prediction.shape != pl.shape:
                    raise ValueError("Prediction shape {} differs from PL {}".format(
                        tuple(prediction.shape), tuple(pl.shape)))
                target_255 = (pl + 1) * 127.5
                prediction_255 = (prediction + 1) * 127.5
                error = float(((prediction_255 - target_255) ** 2).sum().item())
                target_power = float((target_255 ** 2).sum().item())
                if target_power == 0:
                    raise ValueError("Zero-valued PL target for {} sample {}".format(band, index))
                nmse = error / target_power
                image_name = Path(loader.dataset.image_RGB_paths[index]).name
                per_image.append({"experts": num_experts, "seed": seed, "band": band,
                                  "image": image_name, "nmse": nmse})
                error_sum += error
                target_sum += target_power
                nmse_sum += nmse
                if save_images:
                    pixels = prediction_255[0, 0].clamp(0, 255).byte().cpu().numpy()
                    Image.fromarray(pixels, mode="L").save(image_dir / Path(image_name).with_suffix(".png"))
                if (index + 1) % 50 == 0:
                    print("{}: {}/{}".format(band, index + 1, len(loader.dataset)), flush=True)
            count = len(loader.dataset)
            processed = sum(row["band"] == band for row in per_image)
            if processed != count:
                raise RuntimeError("Incomplete evaluation for {}: {} / {}".format(band, processed, count))
            row = {
                "experts": num_experts,
                "seed": seed,
                "band": band,
                "test_samples": count,
                "nmse": error_sum / target_sum,
                "mean_image_nmse": nmse_sum / count,
                "transformer_parameters": sum(p.numel() for p in model.transformer.parameters()),
            }
            summary.append(row)
            print("{}: {}/{} tested, NMSE={:.6f}".format(band, count, count, row["nmse"]))
    suffix = "" if len(loaders) == len(BANDS) else "_" + "_".join(loaders)
    for filename, rows in (("full_test_metrics_recheck{}.csv".format(suffix), summary),
                           ("full_test_per_image{}.csv".format(suffix), per_image)):
        path = run_dir / filename
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved {}".format(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, help="Directory created by the expert-count training script")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data_root", default=None,
                        help="Override the test data root recorded in run_config.yml")
    parser.add_argument("--bands", nargs="+", choices=[band for band, _, _ in BANDS],
                        default=[band for band, _, _ in BANDS])
    parser.add_argument("--save_images", action="store_true",
                        help="Save a predicted PL image for every tested sample")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    config_path = run_dir / "run_config.yml"
    if not config_path.is_file():
        parser.error("Run configuration not found: {}".format(config_path))
    if len(set(args.bands)) != len(args.bands):
        parser.error("--bands contains duplicates")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; choose an available GPU or --device cpu")
    with config_path.open() as handle:
        run_config = yaml.safe_load(handle)
    if not isinstance(run_config, dict) or "config" not in run_config:
        parser.error("Invalid run_config.yml: missing model configuration")
    seed = int(run_config["seed"])
    num_experts = int(run_config["experts"])
    set_seed(seed)
    data_root = args.data_root or run_config.get("test_data_root", "/data1/smr_data/WiCo_data")
    image_size = int(run_config["config"]["architecture"]["vqgan_pl"]["img_size"])
    loaders = load_test_dataloaders(data_root, image_size, args.bands)
    model = load_models(run_dir, run_config, device)
    evaluate(model, loaders, device, run_dir, num_experts, seed, args.save_images)


if __name__ == "__main__":
    main()
