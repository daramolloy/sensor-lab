"""Export the official XFeat backbone (verlab/accelerated_features, Apache-2.0) to ONNX.

Usage: python3 scripts/export_xfeat.py <path to a clone of verlab/accelerated_features> public/models/xfeat.onnx

The exported graph takes one grey image [1, 1, H, W] (H and W multiples of 32, any
scale: the network starts with an instance norm) and returns
  feats [1, 64, H/8, W/8]  L2-normalised dense descriptors,
  kpts  [1, 1, H, W]       keypoint heatmap after the 5x5 non-maximum suppression (0 where not a local max),
  rel   [1, 1, H/8, W/8]   reliability heatmap.
Thresholding, top-k, descriptor sampling and matching run in TypeScript (src/track/xfeat.ts),
following XFeat.detectAndCompute and XFeat.match in modules/xfeat.py.
The fine matcher MLP and LighterGlue are not exported.
"""
import sys

import torch
import torch.nn.functional as F

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from modules.model import XFeatModel  # noqa: E402


class Export(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = XFeatModel().eval()
        self.net.load_state_dict(torch.load(f'{repo}/weights/xfeat.pt', map_location='cpu'))

    def forward(self, x):
        feats, kpts, rel = self.net(x)
        feats = F.normalize(feats, dim=1)
        # XFeat.get_kpts_heatmap: softmax over 65 bins, drop the dustbin, pixel shuffle to full resolution
        s = F.softmax(kpts, 1)[:, :64]
        heat = F.pixel_shuffle(s, 8)
        # XFeat.NMS (kernel 5): keep local maxima only
        heat = heat * (heat == F.max_pool2d(heat, 5, stride=1, padding=2)).float()
        return feats, heat, rel


m = Export().eval()
# Unfold has no dynamic-shape ONNX export; for one channel it equals pixel_unshuffle (checked below)
_unfold_ref = m.net._unfold2d
m.net._unfold2d = lambda x, ws=2: F.pixel_unshuffle(x, ws)
_t = torch.rand(1, 1, 64, 96)
assert torch.equal(_unfold_ref(_t, 8), F.pixel_unshuffle(_t, 8))
x = torch.rand(1, 1, 480, 640)
torch.onnx.export(
    m, (x,), out, input_names=['image'], output_names=['feats', 'kpts', 'rel'], opset_version=17,
    dynamic_axes={'image': {2: 'h', 3: 'w'}, 'feats': {2: 'h8', 3: 'w8'}, 'kpts': {2: 'h', 3: 'w'}, 'rel': {2: 'h8', 3: 'w8'}},
    dynamo=False,
)

# check against PyTorch and the reference heatmap code, on a second size
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

sys.path.insert(0, repo)
x = torch.rand(1, 1, 352, 512)
with torch.no_grad():
    ref = m(x)
    _, K, _ = m.net(x)
    s = F.softmax(K, 1)[:, :64]
    B, _, H, W = s.shape
    heat_ref = s.permute(0, 2, 3, 1).reshape(B, H, W, 8, 8).permute(0, 1, 3, 2, 4).reshape(B, 1, H * 8, W * 8)
    nms = heat_ref == F.max_pool2d(heat_ref, 5, stride=1, padding=2)
    assert torch.allclose(ref[1], heat_ref * nms, atol=1e-7), 'pixel_shuffle differs from the reference heatmap'
sess = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
got = sess.run(None, {'image': x.numpy()})
for name, a, b in zip(['feats', 'kpts', 'rel'], got, ref):
    print(name, a.shape, 'max abs diff', float(np.abs(a - b.numpy()).max()))
