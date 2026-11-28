"""WGA-UIE backbone adapted from WWE-UIE.

WGA-UIE uses the direction-aware wavelet and gradient-guided local affine
blocks in the backbone and omits the upstream white-balance stage.
The release keeps the full model path.
Downsample and Upsample also match the resizing modules in Restormer.
See third_party/ for upstream license notices.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .web import WaveletEnhanceBlock


class LocalGradientFit(nn.Module):
    """Estimate a signed affine model per value channel in overlapping windows."""

    def __init__(self, channels, guide_channels):
        super().__init__()
        self.guide_channels = guide_channels
        self.group_width = channels // guide_channels
        dx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        kernels = torch.stack((dx, dx.T)).unsqueeze(1)
        self.register_buffer("sobel", kernels.repeat(channels + guide_channels, 1, 1, 1))

    @staticmethod
    def average(x):
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

    def coefficients(self, guide, value):
        g = self.guide_channels
        fields = torch.cat((guide, value), dim=1)
        gradient = F.conv2d(F.pad(fields, (1, 1, 1, 1), mode="replicate"),
                            self.sobel.to(fields.dtype), groups=fields.shape[1])
        dx, dy = gradient.unflatten(1, (-1, 2)).unbind(2)
        gx, vx = dx.split((g, value.shape[1]), dim=1)
        gy, vy = dy.split((g, value.shape[1]), dim=1)
        jxx, jxy, jyy = self.average(torch.cat((gx.square(), gx * gy, gy.square()), 1)).chunk(3, 1)
        inv_trace = (jxx + jyy + 1e-6).reciprocal()
        wxx, wxy, wyy = jxx * inv_trace, jxy * inv_trace, jyy * inv_trace
        confidence = ((wxx - wyy).square() + 4 * wxy.square()).clamp(0, 1)
        guide_energy = wxx * jxx + 2 * wxy * jxy + wyy * jyy

        # Each guide serves several value channels. All values retain their own fit.
        vx, vy = (v.unflatten(1, (g, self.group_width)) for v in (vx, vy))
        gx, gy = gx.unsqueeze(2), gy.unsqueeze(2)
        products = (gx * vx, gx * vy + gy * vx, gy * vy, vx.square() + vy.square())
        moments = self.average(torch.cat([v.flatten(1, 2) for v in products], 1))
        xx, xy, yy, energy = (v.unflatten(1, (g, self.group_width)) for v in moments.chunk(4, 1))
        cross = wxx.unsqueeze(2) * xx + wxy.unsqueeze(2) * xy + wyy.unsqueeze(2) * yy
        slope = confidence.unsqueeze(2) * cross / (guide_energy.unsqueeze(2) + energy / 16 + 1e-6)
        return slope, confidence

    def forward(self, guide, value):
        # Moment ratios and the subtraction forming the intercept need FP32 under AMP.
        dtype = value.dtype
        with torch.autocast(device_type=value.device.type, enabled=False):
            if dtype in (torch.float16, torch.bfloat16):
                value = value.float()
            guide = guide.to(value.dtype)
            slope, _ = self.coefficients(guide, value)
            grouped_shape = (self.guide_channels, self.group_width)
            mean_value = self.average(value).unflatten(1, grouped_shape)
            intercept = mean_value - slope * self.average(guide).unsqueeze(2)
            coefficients = torch.cat((slope.flatten(1, 2), intercept.flatten(1, 2)), 1)
            mean_slope, mean_intercept = self.average(coefficients).chunk(2, 1)
            prediction = mean_intercept + (
                mean_slope.unflatten(1, grouped_shape) * guide.unsqueeze(2)
            ).flatten(1, 2)
        return prediction.to(dtype)


class SGFB(nn.Module):
    """Jointly synthesize the local structure prediction and its signed innovation."""

    def __init__(self, feature_channels=48):
        super().__init__()
        from math import gcd
        c = feature_channels
        groups = gcd(c, 4)
        guides = c // groups
        self.guide = nn.Conv2d(c, guides, 1, bias=False)
        self.neighborhood = nn.Conv2d(c, c, 3, groups=groups, padding=1, padding_mode="replicate")
        self.value = nn.Conv2d(c, c, 1)
        self.fit = LocalGradientFit(c, guides)
        self.predict_mix = nn.Conv2d(c, c, 1)
        self.error_mix = nn.Conv2d(c, c, 1, bias=False)
        self.relative_channels = c // 2
        if self.relative_channels:
            self.scale = nn.Parameter(torch.ones(1, self.relative_channels, 1, 1))
            self.offset = nn.Parameter(torch.zeros_like(self.scale))
        self.refine = nn.Conv2d(c, c, 3, groups=groups, padding=1, padding_mode="replicate")
        self.out = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self._restore, x, use_reentrant=False, preserve_rng_state=False)
        return self._restore(x)

    def _restore(self, x):
        value = x + self.value(F.leaky_relu(self.neighborhood(x), 0.1))
        predicted = self.fit(self.guide(x), value)
        error = self.error_mix(value - predicted)
        if self.relative_channels:
            rel, absolute = error.split((self.relative_channels, error.shape[1] - self.relative_channels), 1)
            stats = rel.float() if rel.dtype in (torch.float16, torch.bfloat16) else rel
            var, mean = torch.var_mean(stats, dim=(-2, -1), unbiased=False, keepdim=True)
            rel = ((stats - mean) * torch.rsqrt(var + 1e-5) * self.scale + self.offset).to(rel.dtype)
            error = torch.cat((rel, absolute), dim=1)
        merged = F.leaky_relu(self.predict_mix(predicted), 0.1) + F.leaky_relu(error, 0.1)
        return x + self.out(merged + F.leaky_relu(self.refine(merged), 0.1))


class BasicLayer(nn.Module):
    def __init__(self, feature_channels=48):
        super(BasicLayer, self).__init__()
        self.fwawb = WaveletEnhanceBlock(feature_channels)
        self.sgfb = SGFB(feature_channels)

    def forward(self, x):
        res = x
        x = self.fwawb(x) + x
        x = self.sgfb(x)
        return 0.5 * x + 0.5 * res


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(
                n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(
                n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False
            ),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class myModel(nn.Module):
    def __init__(self, in_channels=3, feature_channels=32):
        super(myModel, self).__init__()
        self.first = nn.Conv2d(
            in_channels, feature_channels, kernel_size=3, stride=1, padding=1
        )
        self.encoder1 = BasicLayer(feature_channels)
        self.down1 = Downsample(feature_channels)
        self.encoder2 = BasicLayer(feature_channels * 2**1)
        self.down2 = Downsample(feature_channels * 2**1)
        self.bottleneck = BasicLayer(feature_channels * 2**2)
        self.up1 = Upsample(feature_channels * 2**2)
        self.decoder1 = BasicLayer(feature_channels * 2**1)
        self.up2 = Upsample(feature_channels * 2**1)
        self.decoder2 = BasicLayer(feature_channels)
        self.out = nn.Conv2d(
            feature_channels, in_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):
        res = x
        x1 = self.first(x)
        x1 = self.encoder1(x1)
        x2 = self.encoder2(self.down1(x1))
        x3 = self.bottleneck(self.down2(x2))
        x = self.up1(x3) + x2
        x = self.decoder1(x)
        x = self.up2(x) + x1
        x = self.decoder2(x)
        out = self.out(x) + res
        return out
