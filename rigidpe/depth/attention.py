import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        (b, c, h, w) = x.size()
        mask = torch.ones((b, h, w), device=x.device)
        y_embed = mask.cumsum(1, dtype=torch.float32)
        x_embed = mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-06
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


def split_feature(feature, num_splits=2, channel_last=False):
    if channel_last:
        (b, h, w, c) = feature.size()
        assert h % num_splits == 0 and w % num_splits == 0
        b_new = b * num_splits * num_splits
        h_new = h // num_splits
        w_new = w // num_splits
        feature = (
            feature.view(b, num_splits, h // num_splits, num_splits, w // num_splits, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b_new, h_new, w_new, c)
        )
    else:
        (b, c, h, w) = feature.size()
        assert h % num_splits == 0 and w % num_splits == 0
        b_new = b * num_splits * num_splits
        h_new = h // num_splits
        w_new = w // num_splits
        feature = (
            feature.view(b, c, num_splits, h // num_splits, num_splits, w // num_splits)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b_new, c, h_new, w_new)
        )
    return feature


def merge_splits(splits, num_splits=2, channel_last=False):
    if channel_last:
        (b, h, w, c) = splits.size()
        new_b = b // num_splits // num_splits
        splits = splits.view(new_b, num_splits, num_splits, h, w, c)
        merge = (
            splits.permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(new_b, num_splits * h, num_splits * w, c)
        )
    else:
        (b, c, h, w) = splits.size()
        new_b = b // num_splits // num_splits
        splits = splits.view(new_b, num_splits, num_splits, c, h, w)
        merge = (
            splits.permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(new_b, c, num_splits * h, num_splits * w)
        )
    return merge


def generate_shift_window_attn_mask(
    input_resolution,
    window_size_h,
    window_size_w,
    shift_size_h,
    shift_size_w,
    device=torch.device("cuda"),
):
    (h, w) = input_resolution
    img_mask = torch.zeros((1, h, w, 1)).to(device)
    h_slices = (
        slice(0, -window_size_h),
        slice(-window_size_h, -shift_size_h),
        slice(-shift_size_h, None),
    )
    w_slices = (
        slice(0, -window_size_w),
        slice(-window_size_w, -shift_size_w),
        slice(-shift_size_w, None),
    )
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = split_feature(
        img_mask, num_splits=input_resolution[-1] // window_size_w, channel_last=True
    )
    mask_windows = mask_windows.view(-1, window_size_h * window_size_w)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(
        attn_mask == 0, 0.0
    )
    return attn_mask


def feature_add_position(feature0, feature1, attn_splits, feature_channels):
    pos_enc = PositionEmbeddingSine(num_pos_feats=feature_channels // 2)
    if attn_splits > 1:
        feature0_splits = split_feature(feature0, num_splits=attn_splits)
        feature1_splits = split_feature(feature1, num_splits=attn_splits)
        position = pos_enc(feature0_splits)
        feature0_splits = feature0_splits + position
        feature1_splits = feature1_splits + position
        feature0 = merge_splits(feature0_splits, num_splits=attn_splits)
        feature1 = merge_splits(feature1_splits, num_splits=attn_splits)
    else:
        position = pos_enc(feature0)
        feature0 = feature0 + position
        feature1 = feature1 + position
    return (feature0, feature1)


def upsample_flow_with_mask(flow, up_mask, upsample_factor, is_depth=False):
    mask = up_mask
    (b, flow_channel, h, w) = flow.shape
    mask = mask.view(b, 1, 9, upsample_factor, upsample_factor, h, w)
    mask = torch.softmax(mask, dim=2)
    multiplier = 1 if is_depth else upsample_factor
    up_flow = F.unfold(multiplier * flow, [3, 3], padding=1)
    up_flow = up_flow.view(b, flow_channel, 9, 1, 1, h, w)
    up_flow = torch.sum(mask * up_flow, dim=2)
    up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
    up_flow = up_flow.reshape(b, flow_channel, upsample_factor * h, upsample_factor * w)
    return up_flow


def single_head_full_attention(q, k, v):
    assert q.dim() == k.dim() == v.dim() == 3
    scores = torch.matmul(q, k.permute(0, 2, 1)) / q.size(2) ** 0.5
    attn = torch.softmax(scores, dim=2)
    out = torch.matmul(attn, v)
    return out


def single_head_split_window_attention(
    q, k, v, num_splits=1, with_shift=False, h=None, w=None, attn_mask=None
):
    assert q.dim() == k.dim() == v.dim() == 3
    assert h is not None and w is not None
    assert q.size(1) == h * w
    (b, _, c) = q.size()
    b_new = b * num_splits * num_splits
    window_size_h = h // num_splits
    window_size_w = w // num_splits
    q = q.view(b, h, w, c)
    k = k.view(b, h, w, c)
    v = v.view(b, h, w, c)
    scale_factor = c**0.5
    if with_shift:
        assert attn_mask is not None
        shift_size_h = window_size_h // 2
        shift_size_w = window_size_w // 2
        q = torch.roll(q, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
        k = torch.roll(k, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
        v = torch.roll(v, shifts=(-shift_size_h, -shift_size_w), dims=(1, 2))
    q = split_feature(q, num_splits=num_splits, channel_last=True)
    k = split_feature(k, num_splits=num_splits, channel_last=True)
    v = split_feature(v, num_splits=num_splits, channel_last=True)
    scores = (
        torch.matmul(q.view(b_new, -1, c), k.view(b_new, -1, c).permute(0, 2, 1))
        / scale_factor
    )
    if with_shift:
        scores += attn_mask.repeat(b, 1, 1)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v.view(b_new, -1, c))
    out = merge_splits(
        out.view(b_new, h // num_splits, w // num_splits, c),
        num_splits=num_splits,
        channel_last=True,
    )
    if with_shift:
        out = torch.roll(out, shifts=(shift_size_h, shift_size_w), dims=(1, 2))
    out = out.view(b, -1, c)
    return out


class SelfAttnPropagation(nn.Module):
    """
    flow propagation with self-attention on feature
    query: feature0, key: feature0, value: flow
    """

    def __init__(self, in_channels, **kwargs):
        super(SelfAttnPropagation, self).__init__()
        self.q_proj = nn.Linear(in_channels, in_channels)
        self.k_proj = nn.Linear(in_channels, in_channels)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self, feature0, flow, local_window_attn=False, local_window_radius=1, **kwargs
    ):
        if local_window_attn:
            return self.forward_local_window_attn(
                feature0, flow, local_window_radius=local_window_radius
            )
        (b, c, h, w) = feature0.size()
        query = feature0.view(b, c, h * w).permute(0, 2, 1)
        query = self.q_proj(query)
        key = self.k_proj(query)
        value = flow.view(b, flow.size(1), h * w).permute(0, 2, 1)
        scores = torch.matmul(query, key.permute(0, 2, 1)) / c**0.5
        prob = torch.softmax(scores, dim=-1)
        out = torch.matmul(prob, value)
        out = out.view(b, h, w, value.size(-1)).permute(0, 3, 1, 2)
        return out

    def forward_local_window_attn(self, feature0, flow, local_window_radius=1):
        assert flow.size(1) == 2 or flow.size(1) == 1
        assert local_window_radius > 0
        (b, c, h, w) = feature0.size()
        value_channel = flow.size(1)
        feature0_reshape = self.q_proj(
            feature0.view(b, c, -1).permute(0, 2, 1)
        ).reshape(b * h * w, 1, c)
        kernel_size = 2 * local_window_radius + 1
        feature0_proj = (
            self.k_proj(feature0.view(b, c, -1).permute(0, 2, 1))
            .permute(0, 2, 1)
            .reshape(b, c, h, w)
        )
        feature0_window = F.unfold(
            feature0_proj, kernel_size=kernel_size, padding=local_window_radius
        )
        feature0_window = (
            feature0_window.view(b, c, kernel_size**2, h, w)
            .permute(0, 3, 4, 1, 2)
            .reshape(b * h * w, c, kernel_size**2)
        )
        flow_window = F.unfold(
            flow, kernel_size=kernel_size, padding=local_window_radius
        )
        flow_window = (
            flow_window.view(b, value_channel, kernel_size**2, h, w)
            .permute(0, 3, 4, 2, 1)
            .reshape(b * h * w, kernel_size**2, value_channel)
        )
        scores = torch.matmul(feature0_reshape, feature0_window) / c**0.5
        prob = torch.softmax(scores, dim=-1)
        out = (
            torch.matmul(prob, flow_window)
            .view(b, h, w, value_channel)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return out


class TransformerLayer(nn.Module):
    def __init__(self, d_model=128, no_ffn=False, ffn_dim_expansion=4):
        super().__init__()
        self.no_ffn = no_ffn
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.merge = nn.Linear(d_model, d_model, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        if not no_ffn:
            self.mlp = nn.Sequential(
                nn.Linear(d_model * 2, d_model * 2 * ffn_dim_expansion, bias=False),
                nn.GELU(),
                nn.Linear(d_model * 2 * ffn_dim_expansion, d_model, bias=False),
            )
            self.norm2 = nn.LayerNorm(d_model)
        self.depth_projection = None

    def forward(
        self, source, target, *, h, w, splits, shifted, mask, encoding, geometry, cross
    ):
        (q, k, v) = (self.q_proj(source), self.k_proj(target), self.v_proj(target))
        enabled = encoding is not None and (encoding.method != "rayrope" or cross)
        output_factors = None
        if enabled:
            depths = None
            if self.depth_projection is not None:
                depths = (self.depth_projection(source), self.depth_projection(target))
            (q, k, v, output_factors) = encoding.encode(
                q, k, v, geometry, cross, depths
            )
        if splits > 1:
            message = single_head_split_window_attention(
                q, k, v, num_splits=splits, with_shift=shifted, h=h, w=w, attn_mask=mask
            )
        else:
            message = single_head_full_attention(q, k, v)
        if enabled:
            message = encoding.decode(message, geometry, output_factors)
        message = self.norm1(self.merge(message))
        if not self.no_ffn:
            message = self.norm2(self.mlp(torch.cat((source, message), dim=-1)))
        return source + message


class TransformerBlock(nn.Module):
    def __init__(self, d_model=128, ffn_dim_expansion=4):
        super().__init__()
        self.self_attn = TransformerLayer(d_model, True, ffn_dim_expansion)
        self.cross_attn_ffn = TransformerLayer(d_model, False, ffn_dim_expansion)

    def forward(self, source, target, **kwargs):
        source = self.self_attn(source, source, cross=False, **kwargs)
        return self.cross_attn_ffn(source, target, cross=True, **kwargs)


class FeatureTransformer(nn.Module):
    def __init__(self, num_layers=6, d_model=128, ffn_dim_expansion=4, method="none"):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, ffn_dim_expansion) for _ in range(num_layers)]
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if method == "rayrope":
            for layer in self.layers:
                head = nn.Linear(d_model, 2)
                nn.init.zeros_(head.weight)
                with torch.no_grad():
                    head.bias.copy_(torch.tensor([0.0, 3.0]))
                layer.cross_attn_ffn.depth_projection = head

    def forward(self, feature0, feature1, *, splits, encoding=None, geometry=None):
        (b, c, h, w) = feature0.shape
        feature0 = feature0.flatten(-2).permute(0, 2, 1)
        feature1 = feature1.flatten(-2).permute(0, 2, 1)
        mask = None
        if splits > 1:
            mask = generate_shift_window_attn_mask(
                (h, w),
                h // splits,
                w // splits,
                h // splits // 2,
                w // splits // 2,
                device=feature0.device,
            )
        concat0 = torch.cat((feature0, feature1), 0)
        concat1 = torch.cat((feature1, feature0), 0)
        for i, layer in enumerate(self.layers):
            concat0 = layer(
                concat0,
                concat1,
                h=h,
                w=w,
                splits=splits,
                shifted=splits > 1 and i % 2 == 1,
                mask=mask,
                encoding=encoding,
                geometry=geometry,
            )
            concat1 = torch.cat(concat0.chunk(2, 0)[::-1], 0)
        (feature0, feature1) = concat0.chunk(2, 0)
        return tuple(
            (
                x.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
                for x in (feature0, feature1)
            )
        )
