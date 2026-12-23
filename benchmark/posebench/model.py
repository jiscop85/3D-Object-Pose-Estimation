"""One small network for all three tasks: for every pixel, which object it shows and which point on that object."""
import torch
from torch import nn

from .objects import objects


def layer(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


def block(a, b, stride=1):
    return nn.Sequential(layer(a, b, stride), layer(b, b))


class CoordinateNet(nn.Module):
    """U-Net with only two layers at full resolution, where they cost most on a CPU.

    Output: class scores (background first) and object coordinates divided by half the object's size."""

    def __init__(self, width=16, classes=None):
        super().__init__()
        self.classes = classes or len(objects())
        w = [width, width * 2, width * 4, width * 6]
        self.down = nn.ModuleList([layer(3, w[0]), block(w[0], w[1], 2), block(w[1], w[2], 2), block(w[2], w[3], 2)])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), layer(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], self.classes + 1 + 3, 1)

    def forward(self, x):
        skips = []
        for stage in self.down:
            x = stage(x)
            skips.append(x)
        for stage, skip in zip(self.up, skips[-2::-1]):
            x = stage(torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), skip], 1))
        y = self.head(x)
        return y[:, :self.classes + 1], y[:, self.classes + 1:]


def to_input(rgb):
    """uint8 images, N x H x W x 3, to network input. Each image is scaled to the same brightness and contrast."""
    x = torch.as_tensor(rgb).permute(0, 3, 1, 2).float()
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1)


def coordinate_loss(prediction, target, labels, symmetries):
    """Mean absolute error of the coordinates. Every instance is compared with all equivalent poses of the object and
    the closest one counts, so that the network is not punished for a difference nobody can see."""
    total, count = prediction.new_zeros(()), 0
    p, t = prediction.permute(0, 2, 3, 1), target.permute(0, 2, 3, 1)
    for k, (sym, half) in enumerate(symmetries, 1):
        mask = labels == k
        if not mask.any():
            continue
        image = torch.nonzero(mask)[:, 0]
        x = torch.einsum("sji,nj->sni", sym, t[mask]) / half                   # S^T x
        error = (p[mask][None] - x).abs().sum(-1)
        per_image = error.new_zeros(len(sym), len(labels)).index_add_(1, image, error)
        total = total + per_image.min(0).values.sum()
        count += len(image)
    return total / max(count, 1)


def symmetry_tensors():
    return [(torch.tensor(m.symmetries, dtype=torch.float32), torch.tensor(m.extent, dtype=torch.float32))
            for m in objects()]
