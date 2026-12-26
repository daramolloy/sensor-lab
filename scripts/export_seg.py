"""Export torchvision LRASPP-MobileNetV3-Large (BSD-3-Clause) to ONNX for the browser.

The graph takes an ImageNet-normalised NCHW float32 image of any size and
returns per-pixel class ids (uint8, 21 PASCAL VOC classes) at the input size:
the argmax runs inside the model so the browser does not read back logits.

Usage: python3 scripts/export_seg.py [out.onnx]
"""
import sys

import torch
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

out = sys.argv[1] if len(sys.argv) > 1 else 'public/models/lraspp_mbv3.onnx'
weights = LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
net = lraspp_mobilenet_v3_large(weights=weights).eval()


class Labels(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)['out'].argmax(1).to(torch.uint8)


x = torch.randn(1, 3, 288, 384)
torch.onnx.export(
    Labels(net), (x,), out, input_names=['image'], output_names=['labels'], opset_version=17,
    dynamic_axes={'image': {2: 'h', 3: 'w'}, 'labels': {1: 'h', 2: 'w'}}, dynamo=False,
)
print('wrote', out, 'classes', weights.meta['categories'])
