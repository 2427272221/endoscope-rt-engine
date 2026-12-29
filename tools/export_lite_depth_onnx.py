"""Export a photometric prior, not a metric or clinically trained depth model.

Fit a small pointwise CNN to synthetic inverse-square illumination with variable
reflectance. RGB input is in [0, 1]; output d encodes the factor 0.45 + 1.75*d.
No LDPolypVideo frames or external weights are used for fitting.
"""
from pathlib import Path

import onnx
import torch
from torch import nn

OUTPUT = Path(__file__).resolve().parents[1] / 'models/endo_depth_lite.onnx'


class EndoDepthLite(nn.Module):
    def __init__(self):
        super().__init__()
        axis = torch.linspace(-1, 1, 128)
        r2 = axis[:, None].square() + axis.square()
        self.register_buffer('gain', (1 - .35 * r2.clamp_max(1)).reciprocal())
        self.smooth = nn.AvgPool2d(5, stride=1, padding=2, count_include_pad=False)
        self.regressor = nn.Sequential(nn.Conv2d(3, 12, 1), nn.ReLU(),
                                       nn.Conv2d(12, 8, 1), nn.ReLU(),
                                       nn.Conv2d(8, 1, 1), nn.Sigmoid())

    def forward(self, rgb):
        return self.regressor(self.smooth(rgb) * self.gain)


def fit():
    torch.manual_seed(610)
    torch.set_num_threads(1)
    model = EndoDepthLite()
    optimizer = torch.optim.Adam(model.parameters(), lr=.012)
    # Sample local patches after radial correction. Vary color and exposure
    # independently of depth; sensor clipping makes very close walls ambiguous.
    for _ in range(600):
        z = .45 + 1.75 * torch.rand(1, 1, 32, 32)
        red = torch.rand_like(z) * .65
        color = torch.cat((1 + red, 1 - .4 * red, 1 - .65 * red), dim=1)
        exposure = .85 + .3 * torch.rand_like(z)
        rgb = (color * exposure * (106 / 255) / z.square()).clamp_max(1)
        predicted = model.regressor(rgb)
        loss = (predicted - (z - .45) / 1.75).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def main():
    model = fit()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, 128, 128), str(OUTPUT), dynamo=False,
                      input_names=['rgb'], output_names=['relative_depth'], opset_version=17)
    onnx.checker.check_model(str(OUTPUT))
    size = OUTPUT.stat().st_size
    if size >= 1_500_000:
        raise ValueError('depth model exceeds size budget')
    print(f'{OUTPUT.name}: {size:,} B (synthetic illumination prior)')


if __name__ == '__main__':
    main()
