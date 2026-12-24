"""Runs the network with PyTorch or, without PyTorch installed, with ONNX Runtime. Both return the same numbers.

    python -m posebench.runtime        exports results/coordinate_net.onnx, checks it and compares the speed
"""
import json
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
WEIGHTS, ONNX = RESULTS / "coordinate_net.npz", RESULTS / "coordinate_net.onnx"


def normalised(rgb):
    """The numpy twin of ``model.to_input`` for one image."""
    x = rgb[None].transpose(0, 3, 1, 2).astype(np.float32)
    return (x - x.mean()) / (x.std(ddof=1) + 1)


def probabilities(scores):
    e = np.exp(scores - scores.max(0))
    return e / e.sum(0)


class Torch:
    """A colour image in; class probabilities (classes, H, W) and coordinates (H, W, 3) out."""

    def __init__(self, path=WEIGHTS, threads=None):
        import torch

        from .train import restore
        if threads:
            torch.set_num_threads(threads)
        self.torch, (self.net, _) = torch, restore(path)

    def __call__(self, rgb):
        with self.torch.inference_mode():
            scores, coordinates = self.net(self.torch.from_numpy(normalised(rgb)))
        return probabilities(scores[0].numpy()), coordinates[0].numpy().transpose(1, 2, 0)


class Onnx:
    def __init__(self, path=ONNX, threads=None):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, rgb):
        scores, coordinates = self.session.run(None, {"image": normalised(rgb)})
        return probabilities(scores[0]), coordinates[0].transpose(1, 2, 0)


RUNTIMES = {"torch": Torch, "onnx": Onnx}


def export(path=ONNX):
    import torch

    from .dataset import CAMERA
    from .train import restore
    torch.onnx.export(restore(WEIGHTS)[0], (torch.zeros(1, 3, CAMERA.height, CAMERA.width),), str(path),
                      input_names=["image"], output_names=["scores", "coordinates"], external_data=False)


def compare(images, repeats=5):
    """Largest difference between the runtimes, and median time of the network alone in milliseconds."""
    out = {"largest_difference": 0.0, "ms": {}}
    a, b = Torch(), Onnx()
    for rgb in images:
        out["largest_difference"] = max(out["largest_difference"],
                                        *(float(np.abs(x - y).max()) for x, y in zip(a(rgb), b(rgb))))
    for threads in (1, 2):
        for name, make in RUNTIMES.items():
            net, seconds = make(threads=threads), []
            for rgb in list(images) * repeats:
                start = time.perf_counter()
                net(rgb)
                seconds.append(time.perf_counter() - start)
            out["ms"][f"{name}, {threads} thread{'s' * (threads > 1)}"] = round(float(np.median(seconds)) * 1e3, 1)
    return out


if __name__ == "__main__":
    from .dataset import load
    export()
    result = compare([load("val", i).rgb for i in range(20)])
    (RESULTS / "runtimes.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
