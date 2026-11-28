"""Single-pass block analysis, smooth synthesis and zero-mean phase correction."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class WaveletEnhanceBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c = self.channels = channels
        r = self.rank = max(1, c // 8)
        haar = torch.tensor([[1., 1., 1., 1.], [-1., -1., 1., 1.],
                             [-1., 1., -1., 1.], [1., -1., -1., 1.]]) / 2
        self.register_buffer("basis", haar.reshape(4, 2, 2))
        self.block = nn.Conv2d(c, c, 2, stride=2, bias=False)
        group = torch.arange(c) * r // c
        self.register_buffer("membership", F.one_hot(group, r).T.contiguous().float())
        self.channel_weights = nn.Parameter(torch.ones(c))
        # One signed neighboring predictor per orientation, excluding the center.
        templates = torch.tensor([[[0., 0., 0.], [.5, 0., .5], [0., 0., 0.]],
                                  [[0., .5, 0.], [0., 0., 0.], [0., .5, 0.]],
                                  [[.25, 0., .25], [0., 0., 0.], [.25, 0., .25]]])
        self.register_buffer("neighbor", templates[:, None].repeat_interleave(r, 0))
        self.threshold = nn.Conv2d(r, 3*r, 1)
        self.adjust = nn.Conv2d(4*r, c, 1, bias=False)
        self.strength = nn.Parameter(torch.zeros(3, r))
        nn.init.zeros_(self.adjust.weight)
        self.post = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
                                  nn.Conv2d(c, c, 1, bias=False))

    def analysis_kernel(self, project):
        detail = self.basis[:, None, None] * project[None, :, :, None, None]
        return torch.cat((self.block.weight, detail.flatten(0, 1)), 0)

    def synthesis_kernel(self, project):
        lift = self.strength.clamp(0, 1)[..., None] * project
        return (lift[..., None, None] * self.basis[1:, None, None]).flatten(0, 1)

    def forward(self, x):
        project = F.normalize(self.membership * self.channel_weights, dim=1)
        return self._restore(x, self.analysis_kernel(project), self.synthesis_kernel(project))

    @torch.no_grad()
    def for_inference(self):
        """Return an independent inference module with input-independent kernels baked."""
        project = F.normalize(self.membership * self.channel_weights, dim=1)
        return _BakedWEB(self, self.analysis_kernel(project), self.synthesis_kernel(project))

    def _restore(self, x, analysis_weight, phase_weight):
        height, width = x.shape[-2:]
        source = x if min(height, width) >= 2 else F.pad(
            x, (0, int(width == 1), 0, int(height == 1)), mode="replicate")
        analysis = F.conv2d(source, analysis_weight, stride=2)
        broad, low, detail = analysis.split((self.channels, self.rank, 3*self.rank), dim=1)
        condition = low + low.mean((-2,-1), keepdim=True)
        predicted = F.conv2d(detail, self.neighbor, padding=1, groups=3*self.rank)
        threshold = F.softplus(self.threshold(condition)) + 1e-4
        coherence = (2 * detail * predicted).clamp_min(0) / (
            detail.square() + predicted.square() + threshold.square())
        evidence = coherence * detail.abs()
        # A doubtful observed coefficient yields a negative signed innovation;
        # a repeatable one yields a positive reinforcement in its own sign.
        innovation = (1.5 * coherence - 1) * detail
        smooth = self.post(broad + self.adjust(torch.cat((condition, evidence), 1)))
        smooth = F.interpolate(smooth, size=(height, width), mode="bilinear", align_corners=False)
        phase = F.conv_transpose2d(innovation, phase_weight, stride=2)
        # Use the same sampling origin and floor-sized grid as the original WEB.
        if phase.shape[-2:] != (height, width):
            phase = F.pad(phase, (0, width-phase.shape[-1], 0, height-phase.shape[-2]))
        return smooth + phase


class _BakedWEB(nn.Module):
    def __init__(self, web, analysis_weight, phase_weight):
        super().__init__()
        self.channels, self.rank = web.channels, web.rank
        self.register_buffer("analysis_weight", analysis_weight.detach().clone())
        self.register_buffer("phase_weight", phase_weight.detach().clone())
        self.register_buffer("neighbor", web.neighbor.detach().clone())
        self.threshold = copy.deepcopy(web.threshold)
        self.adjust = copy.deepcopy(web.adjust)
        self.post = copy.deepcopy(web.post)
        self.requires_grad_(False).eval()

    def forward(self, x):
        return WaveletEnhanceBlock._restore(self, x, self.analysis_weight, self.phase_weight)


def for_inference(model):
    """Keep the trainable model intact, including its checkpoint format."""
    result = copy.deepcopy(model).eval()
    for parent in result.modules():
        if isinstance(getattr(parent, "fwawb", None), WaveletEnhanceBlock):
            parent.fwawb = parent.fwawb.for_inference()
    return result.requires_grad_(False)
