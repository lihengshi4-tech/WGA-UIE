# WGA-UIE

A Lightweight Wavelet-Guided Adaptive Network for Underwater Image Enhancement.

WGA-UIE is a PyTorch encoder-decoder with residual connections. At each of its
five stages, DWRB processes the features before GLARB.

- **DWRB (Direction-Aware Wavelet Reconstruction Block)** performs 2D Haar DWT
  analysis within a strided convolution. It uses directional agreement to
  adjust the detail coefficients and reconstructs a detail correction through
  partial Haar IDWT synthesis, alongside a smooth reconstruction branch.
- **GLARB (Gradient-Guided Local Affine Restoration Block)** estimates local
  affine coefficients from feature gradients and uses them to combine a
  structure prediction with a residual detail correction.

The model is implemented in [models/model.py](models/model.py). The DWRB and
its Haar analysis and synthesis are in [models/web.py](models/web.py).
The source uses the class names `myModel`, `WaveletEnhanceBlock`, and `SGFB`
for WGA-UIE, DWRB, and GLARB, respectively.

## Install

The model depends on PyTorch. The example below was verified with Python 3.12
and PyTorch 2.5.1. From the repository root, run

```bash
python -m pip install -r requirements.txt
```

## Run a forward pass

```python
import torch

from models import WGAUIE

model = WGAUIE().eval()
x = torch.rand(1, 3, 64, 84)

with torch.inference_mode():
    y = model(x)

print(y.shape)  # torch.Size([1, 3, 64, 84])
```

Pass floating-point RGB tensors of shape `(N, 3, H, W)` using values in
`[0, 1]`. Both spatial dimensions must be positive multiples of four. The model
returns a tensor of the same shape. The example uses randomly initialized
weights to check the forward pass. Trained weights are required for meaningful
image enhancement.

## Acknowledgments

The backbone adapts [WWE-UIE](https://github.com/chingheng0808/WWE-UIE).
Its resizing modules also match those in
[Restormer](https://github.com/swz30/Restormer). The respective upstream terms
are in [third_party/](third_party/).
