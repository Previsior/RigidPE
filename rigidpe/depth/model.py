import torch
import torch.nn.functional as F
import torch.nn as nn
from .attention import (
    FeatureTransformer,
    SelfAttnPropagation,
    feature_add_position,
    upsample_flow_with_mask,
)
from .position import GeometryEncoding


def coords_grid(b, h, w, homogeneous=False, device=None):
    (y, x) = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    coords = [x, y, torch.ones_like(x)] if homogeneous else [x, y]
    return torch.stack(coords, 0).float()[None].repeat(b, 1, 1, 1)


class ResidualBlock(nn.Module):
    def __init__(
        self, in_planes, planes, norm_layer=nn.InstanceNorm2d, stride=1, dilation=1
    ):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes,
            planes,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
            stride=stride,
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
            bias=False,
        )
        self.relu = nn.ReLU(inplace=True)
        self.norm1 = norm_layer(planes)
        self.norm2 = norm_layer(planes)
        if not stride == 1 or in_planes != planes:
            self.norm3 = norm_layer(planes)
        if stride == 1 and in_planes == planes:
            self.downsample = None
        else:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride), self.norm3
            )

    def forward(self, x):
        y = x
        y = self.relu(self.norm1(self.conv1(y)))
        y = self.relu(self.norm2(self.conv2(y)))
        if self.downsample is not None:
            x = self.downsample(x)
        return self.relu(x + y)


class CNNEncoder(nn.Module):
    def __init__(
        self,
        output_dim=128,
        norm_layer=nn.InstanceNorm2d,
        num_output_scales=1,
        return_all_scales=False,
        **kwargs,
    ):
        super(CNNEncoder, self).__init__()
        feature_dims = [64, 96, 128]
        self.conv1 = nn.Conv2d(
            3, feature_dims[0], kernel_size=7, stride=2, padding=3, bias=False
        )
        self.norm1 = norm_layer(feature_dims[0])
        self.relu1 = nn.ReLU(inplace=True)
        self.in_planes = feature_dims[0]
        self.layer1 = self._make_layer(feature_dims[0], stride=1, norm_layer=norm_layer)
        self.layer2 = self._make_layer(feature_dims[1], stride=2, norm_layer=norm_layer)
        if num_output_scales != 1 or return_all_scales:
            raise ValueError("Depth estimation uses a single 1/8 feature scale")
        self.layer3 = self._make_layer(feature_dims[2], stride=2, norm_layer=norm_layer)
        self.conv2 = nn.Conv2d(feature_dims[2], output_dim, 1, 1, 0)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1, dilation=1, norm_layer=nn.InstanceNorm2d):
        layer1 = ResidualBlock(
            self.in_planes, dim, norm_layer=norm_layer, stride=stride, dilation=dilation
        )
        layer2 = ResidualBlock(
            dim, dim, norm_layer=norm_layer, stride=1, dilation=dilation
        )
        layers = (layer1, layer2)
        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.conv2(x)
        return [x]


def correlation_softmax_depth(
    feature0,
    feature1,
    intrinsics,
    pose,
    depth_candidates,
    depth_from_argmax=False,
    pred_bidir_depth=False,
):
    (b, c, h, w) = feature0.size()
    assert depth_candidates.dim() == 4
    scale_factor = c**0.5
    if pred_bidir_depth:
        (feature0, feature1) = (
            torch.cat((feature0, feature1), dim=0),
            torch.cat((feature1, feature0), dim=0),
        )
        intrinsics = intrinsics.repeat(2, 1, 1)
        pose = torch.cat((pose, torch.inverse(pose)), dim=0)
        depth_candidates = depth_candidates.repeat(2, 1, 1, 1)
    warped_feature1 = warp_with_pose_depth_candidates(
        feature1, intrinsics, pose, 1.0 / depth_candidates
    )
    correlation = (feature0.unsqueeze(2) * warped_feature1).sum(1) / scale_factor
    match_prob = F.softmax(correlation, dim=1)
    if depth_from_argmax:
        index = torch.argmax(match_prob, dim=1, keepdim=True)
        depth = torch.gather(depth_candidates, dim=1, index=index)
    else:
        depth = (match_prob * depth_candidates).sum(dim=1, keepdim=True)
    return (depth, match_prob)


def warp_with_pose_depth_candidates(
    feature1,
    intrinsics,
    pose,
    depth,
    clamp_min_depth=0.001,
    grid_sample_disable_cudnn=False,
):
    """
    feature1: [B, C, H, W]
    intrinsics: [B, 3, 3]
    pose: [B, 4, 4]
    depth: [B, D, H, W]
    """
    assert intrinsics.size(1) == intrinsics.size(2) == 3
    assert pose.size(1) == pose.size(2) == 4
    assert depth.dim() == 4
    (b, d, h, w) = depth.size()
    c = feature1.size(1)
    with torch.no_grad():
        grid = coords_grid(b, h, w, homogeneous=True, device=depth.device)
        points = torch.inverse(intrinsics).bmm(grid.view(b, 3, -1))
        points = torch.bmm(pose[:, :3, :3], points).unsqueeze(2).repeat(
            1, 1, d, 1
        ) * depth.view(b, 1, d, h * w)
        points = points + pose[:, :3, -1:].unsqueeze(-1)
        points = torch.bmm(intrinsics, points.view(b, 3, -1)).view(b, 3, d, h * w)
        pixel_coords = points[:, :2] / points[:, -1:].clamp(min=clamp_min_depth)
        x_grid = 2 * pixel_coords[:, 0] / (w - 1) - 1
        y_grid = 2 * pixel_coords[:, 1] / (h - 1) - 1
        grid = torch.stack([x_grid, y_grid], dim=-1)
    with torch.backends.cudnn.flags(enabled=not grid_sample_disable_cudnn):
        warped_feature = F.grid_sample(
            feature1,
            grid.view(b, d * h, w, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).view(b, c, d, h, w)
    return warped_feature


class UniMatchDepth(nn.Module):
    """UniMatch scale1, 1/8 CNN features, six self/cross blocks, no refinement.

    Backbone/state-dict names and the depth forward follow upstream commit
    943a99006950ab6c84ea72a72beb147fdd03c19a. Geometry only augments feature
    attention; plane-sweep matching and depth propagation remain unchanged.
    """

    def __init__(self, method="rigidpe", representation="low_order"):
        super().__init__()
        self.backbone = CNNEncoder(output_dim=128, num_output_scales=1)
        self.transformer = FeatureTransformer(method=method)
        self.feature_flow_attn = SelfAttnPropagation(in_channels=128)
        self.upsampler = nn.Sequential(
            nn.Conv2d(130, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 8**2 * 9, 1, 1, 0),
        )
        self.position = (
            None if method == "none" else GeometryEncoding(method, representation)
        )

    def forward(
        self,
        img0,
        img1,
        *,
        intrinsics,
        pose,
        attn_type="swin",
        attn_splits_list=(2,),
        prop_radius_list=(-1,),
        min_depth=0.1,
        max_depth=2.0,
        num_depth_candidates=64,
        task="depth",
        **kwargs,
    ):
        if (
            task != "depth"
            or attn_type != "swin"
            or len(attn_splits_list) != 1
            or (len(prop_radius_list) != 1)
        ):
            raise ValueError(
                "Only the original single-scale, 2D Swin depth path is supported"
            )
        if kwargs:
            raise TypeError(f"Unsupported depth arguments: {tuple(kwargs)}")
        if img0.shape != img1.shape or any(
            (d % (8 * attn_splits_list[0]) for d in img0.shape[-2:])
        ):
            raise ValueError(
                "Paired images must have equal shapes divisible by 8 * attention splits"
            )
        features = self.backbone(torch.cat((img0, img1), 0))[0]
        (feature0, feature1) = features.chunk(2, 0)
        (b, _, h, w) = feature0.shape
        intrinsics_curr = intrinsics.clone()
        intrinsics_curr[:, :2] = intrinsics_curr[:, :2] / 8
        geometry = None
        if self.position is not None:
            geometry = self.position.prepare(intrinsics, pose, h, w, img0.shape[-2:])
        (feature0, feature1) = feature_add_position(
            feature0, feature1, attn_splits_list[0], 128
        )
        (feature0, feature1) = self.transformer(
            feature0,
            feature1,
            splits=attn_splits_list[0],
            encoding=self.position,
            geometry=geometry,
        )
        candidates = torch.linspace(min_depth, max_depth, num_depth_candidates).type_as(
            feature0
        )
        candidates = candidates.view(1, num_depth_candidates, 1, 1).repeat(b, 1, h, w)
        inverse_depth = correlation_softmax_depth(
            feature0, feature1, intrinsics_curr, pose, candidates
        )[0]
        predictions = []
        if self.training:
            predictions.append(
                F.interpolate(
                    inverse_depth, scale_factor=8, mode="bilinear", align_corners=True
                )
            )
        inverse_depth = self.feature_flow_attn(
            feature0,
            inverse_depth.detach(),
            local_window_attn=prop_radius_list[0] > 0,
            local_window_radius=prop_radius_list[0],
        )
        padded = torch.cat((inverse_depth, torch.zeros_like(inverse_depth)), 1)
        mask = self.upsampler(torch.cat((padded, feature0), 1))
        up = upsample_flow_with_mask(padded, mask, upsample_factor=8, is_depth=True)
        predictions.append(up.clamp(min=min_depth, max=max_depth)[:, :1])
        return {"flow_preds": [1.0 / x.squeeze(1) for x in predictions]}

    def load_pretrained(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        incompatible = self.load_state_dict(state, strict=False)
        allowed = lambda name: (
            name.startswith("position.") or ".depth_projection." in name
        )
        if incompatible.unexpected_keys or any(
            (not allowed(k) for k in incompatible.missing_keys)
        ):
            raise RuntimeError(f"Incompatible GMFlow initialization: {incompatible}")
        return incompatible
