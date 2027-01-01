"""Trains the coordinate network on the synthetic training split: ``python -m posebench.train``."""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .dataset import SPLITS, degrade, load
from .model import CoordinateNet, coordinate_loss, symmetry_tensors, to_input

ROOT = Path(__file__).resolve().parents[1]


HIDDEN = .5                    # as in ``diagnose``: parts with a smaller visible share count as mostly hidden


def hidden_pixels(scene, hidden=HIDDEN):
    """Pixels of the parts that are less than ``hidden`` visible. Parts seen too little to be evaluated (fewer than
    ``MIN_VISIBLE`` of them or 20 pixels) are not among them."""
    out = np.zeros(scene.labels.shape, bool)
    for g in scene.instances:
        if g.visible < hidden:
            out |= scene.labels == g.object_id
    return out


def arrays(job):
    s = load(*job)
    return s.rgb, s.labels, s.coordinates.astype(np.float16), hidden_pixels(s)


def training_arrays(n, processes=2):
    with Pool(processes) as pool:
        columns = zip(*pool.imap(arrays, [("train", i) for i in range(n)], chunksize=50))
    return tuple(np.stack(c) for c in columns)


def segmentation_loss(scores, labels, hidden, weight=1.0):
    """Cross entropy per pixel, averaged over all pixels; pixels of mostly hidden parts count ``weight`` times. The
    network calls much of a mostly hidden pin background, and these pixels are few. With weight 1 this is the plain
    mean cross entropy the published network was trained with."""
    if weight == 1:
        return torch.nn.functional.cross_entropy(scores, labels)
    each = torch.nn.functional.cross_entropy(scores, labels, reduction="none")
    return (each * (1 + (weight - 1) * hidden)).mean()


def augment(rgb, rng):
    """Random degradation of the picture, milder on average than in the test conditions."""
    kind = rng.choice(["clean", "clean", "noise", "blur", "dark"])
    if kind == "clean":
        return rgb
    a = rng.uniform(0, 1)
    return (rgb * (1 - a) + degrade(rgb, kind, int(rng.integers(1 << 31))).astype(np.float32) * a).astype(np.uint8)


def train(steps, batch=16, scenes=None, rate=2e-3, seed=0, hidden_weight=1.0, log=print):
    torch.manual_seed(seed)
    rng, start = np.random.default_rng(seed), time.time()
    rgb, labels, coordinates, hidden = training_arrays(scenes or SPLITS["train"][0])
    log(f"{len(rgb)} scenes in {time.time() - start:.0f} s")
    net, symmetries = CoordinateNet().to(memory_format=torch.channels_last), symmetry_tensors()
    optimiser = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps, pct_start=.1)
    history, start = [], time.time()
    for step in range(steps):
        i = rng.integers(len(rgb), size=batch)
        x = to_input(np.stack([augment(rgb[j], rng) for j in i])).to(memory_format=torch.channels_last)
        y = torch.as_tensor(labels[i]).long()
        t = torch.as_tensor(coordinates[i].astype(np.float32)).permute(0, 3, 1, 2)
        scores, prediction = net(x)
        segmentation = segmentation_loss(scores, y, torch.as_tensor(hidden[i]).float(), hidden_weight)
        position = coordinate_loss(prediction, t, y, symmetries)
        optimiser.zero_grad()
        (segmentation + position).backward()
        optimiser.step()
        schedule.step()
        history.append((segmentation.item(), position.item()))
        if step % 100 == 99:
            a, b = np.mean(history[-100:], 0)
            log(f"step {step + 1}  segmentation {a:.4f}  coordinates {b:.4f}  {time.time() - start:.0f} s")
    return net.eval(), {"steps": steps, "batch": batch, "scenes": len(rgb), "seconds": round(time.time() - start),
                        "parameters": sum(p.numel() for p in net.parameters()),
                        **({"hidden_weight": hidden_weight} if hidden_weight != 1 else {})}


def save(net, info, path):
    np.savez_compressed(path, info=json.dumps(info), **{
        k: v.numpy().astype(np.float16) if v.is_floating_point() else v.numpy() for k, v in net.state_dict().items()})


def restore(path):
    f = np.load(path)
    net = CoordinateNet()
    net.load_state_dict({k: torch.as_tensor(f[k]).float() if f[k].dtype == np.float16 else torch.as_tensor(f[k])
                         for k in f.files if k != "info"})
    return net.eval(), json.loads(str(f["info"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--scenes", type=int)
    ap.add_argument("--hidden-weight", type=float, default=1.0,
                    help="how many times the pixels of mostly hidden parts count in the segmentation loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "coordinate_net.npz")
    a = ap.parse_args()
    network, information = train(a.steps, scenes=a.scenes, seed=a.seed, hidden_weight=a.hidden_weight,
                                 log=lambda m: print(m, flush=True))
    save(network, information, a.out)
