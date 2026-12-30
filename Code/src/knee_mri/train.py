"""Train the conditional denoiser, fine-tune six DDIM steps, then fit the guide and calibration."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import code_dir
from .data import check_cache, read_pair, write_json
from .models import ANGLES, corrupt, fidelity, load_checkpoint, magnitude_prediction, make_network
from .operators import SIDE, center_crop, file_hash
from .pipeline import correction_steps, trajectory


SEED = 13
STAGES = {
    "diffusion": ("diffusion_s13", "diffusion"),
    "refine": ("refined_s13", "diffusion"),
    "guide": ("unet_long_s13", "unet"),
    "calibration": ("calibration_s13", "calibration"),
}


def schedule(stage, count, cfg):
    """Preserve the draw order and random streams used for each training stage."""
    epochs = cfg["epochs"]
    if not isinstance(epochs, int) or epochs < 1 or not 0 <= cfg["min_lr"] <= cfg["lr"]:
        raise ValueError(f"Invalid schedule for {stage}")
    if stage == "refine":
        if not 32 <= cfg["height"] <= SIDE:
            raise ValueError("Invalid fine-tuning strip height")
        rng = np.random.default_rng(SEED + 100)
        order = np.concatenate([rng.permutation(count) for _ in range(epochs)])
        tops = rng.integers(0, SIDE - cfg["height"] + 1, size=len(order))
        seeds = rng.integers(0, 2**31, size=len(order))
        return order, tops, seeds
    rng = np.random.default_rng(SEED)
    order = np.concatenate([np.arange(count), *(rng.permutation(count) for _ in range(epochs - 1))])
    levels = rng.integers(0, len(ANGLES) - 1, size=len(order))
    return order, np.zeros(len(order), dtype=int), levels


def stage_loss(stage, net, frozen, pair, missing, peak, step, draw, generator, cfg):
    """Only the active component is trainable. Targets supervise the central ESC crop."""
    zf = torch.complex(pair[0], pair[1])
    truth = torch.complex(pair[2], pair[3])
    shape = (zf.shape[0], SIDE)
    target = center_crop(truth, shape).abs()
    if stage == "diffusion":
        angle = ANGLES[draw]
        noisy = corrupt(truth, zf, missing, angle, generator)
        image = zf + net(zf, noisy, angle, missing)
    elif stage == "refine":
        # Backpropagate the terminal loss through the full six-step trajectory.
        residual = list(trajectory(net, zf, missing, draw, noise=cfg["noise"]))[-1]
        image = zf + residual
    elif stage == "guide":
        prediction = magnitude_prediction(net, center_crop(zf, shape).abs())
        return fidelity(prediction, target, peak)
    elif stage == "calibration":
        with torch.no_grad():
            guide = magnitude_prediction(frozen["guide"], center_crop(zf, shape).abs()).clamp_min(0)
            path = trajectory(frozen["diffusion"], zf, missing, SEED + step, noise=cfg["noise"])
            initial = zf + list(path)[-1]
        # The head was trained with early attenuation and deployed with late detail gain.
        image = list(correction_steps(zf, initial, guide, missing, net=net, training=True,
                                      strength=cfg["strength"], steps=cfg["correction_steps"]))[-1]
    else:
        raise ValueError(stage)
    return fidelity(center_crop(image, shape).abs(), target, peak)


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def run_stage(stage, cfg, cache, meta, output, device):
    folder, kind = STAGES[stage]
    directory = output / folder
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED)
    records = meta["records"]
    order, tops, draws = schedule(stage, len(records), cfg)
    protocol = dict(stage=stage, kind=kind, seed=SEED, **cfg, steps=len(order),
                    cache_index=file_hash(cache / "index.json"), draws=meta["draws"], cohort=meta["cohort"],
                    order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                    torch=str(torch.__version__), device=str(device))
    frozen = {}
    if stage == "refine":
        initial = output / STAGES["diffusion"][0]
        protocol["initial_checkpoint"] = file_hash(initial / "model.pt")
        net = load_checkpoint(initial, device).train().to(memory_format=torch.channels_last)
    elif stage == "calibration":
        inputs = {"diffusion": output / STAGES["refine"][0], "guide": output / STAGES["guide"][0]}
        protocol["parents"] = {key: file_hash(path / "model.pt") for key, path in inputs.items()}
        frozen = {key: load_checkpoint(path, device).requires_grad_(False) for key, path in inputs.items()}
        net = make_network(kind).to(device, memory_format=torch.channels_last)
    else:
        net = make_network(kind).to(device)

    spec = directory / "protocol.json"
    checkpoint = directory / "model.pt"
    resume = directory / "state.pt"
    done = directory / "training.json"
    if spec.exists():
        if json.loads(spec.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Training settings changed in {folder}. Use a new output directory.")
    elif checkpoint.exists() or resume.exists() or done.exists():
        raise FileExistsError(f"Missing training protocol in {folder}. Use a new output directory.")
    else:
        write_json(spec, protocol)
    digest = file_hash(spec)
    if done.exists():
        load_checkpoint(directory, device)
        print(f"Reusing verified {folder}")
        return

    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(order), eta_min=cfg["min_lr"])
    history, elapsed, completed = [], 0., 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["protocol"] != digest:
            raise ValueError("Incompatible training state")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        generator.set_state(saved["rng"])
        history, elapsed, completed = saved["history"], saved["elapsed"], saved["step"]
        del saved

    start = time.monotonic()
    losses = []
    with (cache / "pairs.bin").open("rb") as stream:
        for step in range(completed, len(order)):
            array, columns, peak = read_pair(stream, records[order[step]])
            top = tops[step]
            pair = torch.from_numpy(array[:, top:top + cfg.get("height", SIDE)]).to(device)
            missing = torch.from_numpy(columns).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = stage_loss(stage, net, frozen, pair, missing, peak, step, int(draws[step]), generator, cfg)
            loss.backward()
            if "gradient_clip" in cfg:
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["gradient_clip"])
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
            if (step + 1) % 100 == 0 or step + 1 == len(order):
                value = float(torch.stack(losses).mean())
                if not math.isfinite(value):
                    raise ValueError("Nonfinite training loss")
                losses.clear()
                history.append(dict(step=step + 1, loss=value, lr=scheduler.get_last_lr()[0]))
                print(f"{stage} {step + 1}/{len(order)} loss={value:.5f}", flush=True)
                save_state(resume, dict(protocol=digest, model=net.state_dict(), step=step + 1,
                                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                        history=history, rng=generator.get_state(),
                                        elapsed=elapsed + time.monotonic() - start))

    save_state(checkpoint, dict(protocol=digest, state=net.state_dict()))
    with (directory / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "loss", "lr"])
        writer.writeheader()
        writer.writerows(history)
    write_json(done, dict(protocol=digest, checkpoint_sha256=file_hash(checkpoint),
                          seconds=elapsed + time.monotonic() - start, loss_sha256=file_hash(directory / "loss.csv")))
    resume.unlink()


def train(cache, output, config, device):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    meta = check_cache(cache)
    for stage in STAGES:
        run_stage(stage, config[stage], cache, meta, output, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=code_dir() / "configs/train.json")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train(args.cache, args.output, config, torch.device(args.device))


if __name__ == "__main__":
    main()
