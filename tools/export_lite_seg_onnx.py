"""Offline RGB ROI U-Net. LDPolypVideo boxes provide weak, not pixel, supervision."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/ldpolyp_yolo'
MODEL = ROOT / 'models/polyp_seg_lite.onnx'
SIDE = 128


def block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
    )


class LitePolypUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 12, 3, 2, 1, bias=False),
                                  nn.BatchNorm2d(12), nn.ReLU())
        self.enc1 = block(12, 24, 2)
        self.enc2 = block(24, 40, 2)
        self.middle = nn.Sequential(block(40, 64, 2), block(64, 64), block(64, 64))
        self.dec2 = block(104, 40)
        self.dec1 = block(64, 24)
        self.dec0 = block(36, 12)
        self.head = nn.Conv2d(12, 1, 1)

    def forward(self, rgb):
        def up(x):
            return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        a = self.stem(rgb)
        b = self.enc1(a)
        c = self.enc2(b)
        x = self.dec2(torch.cat((up(self.middle(c)), c), 1))
        x = self.dec1(torch.cat((up(x), b), 1))
        x = self.dec0(torch.cat((up(x), a), 1))
        return up(self.head(x))


def labeled_rois(data, split, limit, seed):
    """Return BGR crops and the box within each crop, using native pixel rounding."""
    labels = sorted((data / 'labels' / split).glob('*.txt'))
    np.random.default_rng(seed).shuffle(labels)
    count = 0
    for label in labels:
        rows = label.read_text(encoding='utf-8').splitlines()
        if not rows:
            continue
        image = cv2.imread(str(data / 'images' / split / (label.stem + '.jpg')))
        if image is None:
            raise ValueError(f'Missing image for {label.name}')
        h, w = image.shape[:2]
        for row in rows:
            cls, cx, cy, bw, bh = map(float, row.split())
            if cls != 0:
                continue
            x, y = max(0, math.floor((cx - bw / 2) * w)), max(0, math.floor((cy - bh / 2) * h))
            r, b = min(w, math.ceil((cx + bw / 2) * w)), min(h, math.ceil((cy + bh / 2) * h))
            if min(r - x, b - y) < 4:
                continue
            dx, dy = math.ceil(.12 * (r - x)), math.ceil(.12 * (b - y))
            l, t = max(0, x - dx), max(0, y - dy)
            yield label.stem, image[t:b+dy, l:r+dx], (x-l, y-t, r-x, b-y), (l, t)
            count += 1
            if count == limit:
                return
    if not count:
        raise ValueError(f'No usable {split} boxes under {data}')


def training_pairs(data, count, seed):
    # Weak prior: inscribed ellipse, with varying box truncation at the image edge.
    for _, crop, (x, y, w, h), _ in labeled_rois(data, 'train', count, seed):
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.ellipse(mask, ((x + (w-1)/2, y + (h-1)/2), (w-1, h-1), 0), 1, -1)
        yield cv2.resize(crop, (SIDE, SIDE)), cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)


def synthetic_pairs(rng, count):
    # Color/shape augmentation for pretraining; evaluation uses different masks and textures.
    for _ in range(count):
        mask = np.zeros((SIDE, SIDE), np.uint8)
        center = tuple(rng.integers(58, 71, 2).tolist())
        axes = tuple(rng.integers(39, 57, 2).tolist())
        cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        base = rng.uniform([35, 40, 95], [120, 135, 215])
        delta = rng.uniform([-50, -60, -35], [45, 35, 65])
        noise = cv2.resize(rng.normal(0, 10, (6, 6, 3)), (SIDE, SIDE))
        image = base + noise + mask[..., None] * delta + rng.normal(0, 4, noise.shape)
        yield cv2.GaussianBlur(image.clip(0, 255).astype(np.uint8), (5, 5), 1), mask


def tensors(pairs):
    images, masks = zip(*pairs)
    x = torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255
    return x, torch.from_numpy(np.stack(masks)[:, None]).float()


def train(data, samples, steps, seed):
    torch.manual_seed(seed)
    model = LitePolypUNet().to(memory_format=torch.channels_last)
    real = tensors(training_pairs(data, samples, seed))
    synth = tensors(synthetic_pairs(np.random.default_rng(seed), 256))
    print(f'train: {len(real[0])} weak ROIs + {len(synth[0])} synthetic', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for step in range(steps):
        if step == steps // 3:
            optimizer.param_groups[0]['lr'] = .0015
        # Keep some synthetic pairs during weak fine-tuning to discourage a fixed ellipse.
        x, y = synth if step < steps // 3 or step % 3 == 0 else real
        ids = torch.randint(len(x), (12,))
        logits = model(x[ids])
        target = y[ids]
        prob = logits.sigmoid()
        dice = (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % 64 == 0 or step == steps - 1:
            print(f'step {step+1}/{steps} loss={loss.item():.4f}', flush=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=MODEL)
    parser.add_argument('--samples', type=int, default=640)
    parser.add_argument('--steps', type=int, default=320)
    parser.add_argument('--seed', type=int, default=405)
    args = parser.parse_args()
    if args.samples < 1 or args.steps < 2:
        parser.error('need positive samples and at least two training steps')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    model = train(args.data, args.samples, args.steps, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, SIDE, SIDE), args.output, dynamo=False,
                      input_names=['rgb'], output_names=['logits'], opset_version=17)
    graph = onnx.load(args.output)
    onnx.checker.check_model(graph)
    size = args.output.stat().st_size
    if size >= 1_500_000:
        raise ValueError(f'Model exceeds size budget: {size} bytes')
    print(f'{args.output.name}: {size} bytes, float RGB [1,3,128,128] -> logits [1,1,128,128]')


if __name__ == '__main__':
    main()
