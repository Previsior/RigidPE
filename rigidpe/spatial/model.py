from __future__ import annotations
import torch
from torch import nn
from rigidpe.backbones.dinov2.models.vision_transformer import DinoVisionTransformer
from rigidpe.models.decoder_only_rec import (
    DecoderOnlyBlock,
    prepare_geometry,
    prepare_prope,
    prepare_urope,
)
from rigidpe.models.geometry import lift_to_plucker_rays
from rigidpe.models.rigid_position import (
    local_direction_map,
    patch_grid_xy,
    patch_rays_and_poses,
)


class SpatialCognitionModel(nn.Module):
    """Randomly initialized patch-only ViT; one consistency logit per view."""

    def __init__(self, config, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.method = str(config.method)
        (self.image_size, self.patch_size) = (
            int(config.input_size),
            int(config.patch_size),
        )
        self.checkpointing = bool(config.activation_checkpointing)
        source = DinoVisionTransformer(
            img_size=self.image_size,
            patch_size=self.patch_size,
            embed_dim=config.embed_dim,
            depth=config.depth,
            num_heads=config.num_heads,
            mlp_ratio=config.mlp_ratio,
            num_register_tokens=0,
            block_chunks=0,
            init_values=1.0,
        )
        with torch.random.fork_rng(devices=[]):
            self.patch_embed = nn.Conv2d(
                9 if self.method == "plucker" else 6,
                config.embed_dim,
                self.patch_size,
                stride=self.patch_size,
            )
            nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
            nn.init.zeros_(self.patch_embed.bias)
        self.patch_position = nn.Parameter(
            source.pos_embed[:, 1:]
            .detach()
            .clone(memory_format=torch.contiguous_format)
        )
        self.blocks = nn.ModuleList(
            [
                DecoderOnlyBlock(block, config, self.method, config.rigidpe)
                for block in source.blocks
            ]
        )
        self.norm = source.norm
        self.head = nn.Linear(config.embed_dim, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.register_buffer(
            "mean", torch.tensor(mean).view(1, 1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(std).view(1, 1, 3, 1, 1), persistent=False
        )

    def forward(self, images, rotation, center, focal):
        (b, views, _, h, w) = images.shape
        if (h, w) != (self.image_size, self.image_size):
            raise ValueError("Images do not match model.input_size")
        camera = dict(rotation=rotation, center=center, focal=focal)
        rgb = (images - self.mean) / self.std
        if self.method == "plucker":
            with torch.autocast(device_type=images.device.type, enabled=False):
                geometry_input = lift_to_plucker_rays(rotation, center, focal, h, w)
        else:
            geometry_input = local_direction_map(focal, h)
        content = self.patch_embed(torch.cat((rgb, geometry_input), 2).flatten(0, 1))
        content = content.flatten(2).transpose(1, 2) + self.patch_position.to(
            content.dtype
        )
        patches = content.shape[1]
        content = content.reshape(b, views * patches, -1)
        factors = None
        attention = self.blocks[0].attention
        if self.method == "rigidpe":
            (_, token_r, token_c) = patch_rays_and_poses(
                rotation, center, focal, image_size=h, patch_size=self.patch_size
            )
            prepare_kwargs = {}
            if getattr(attention.rigidpe, "rope2d_dim", 0):
                grid = h // self.patch_size
                prepare_kwargs["patch_xy"] = patch_grid_xy(
                    grid, grid, device=images.device
                ).repeat(views, 1)
            factors = attention.rigidpe.prepare(
                token_r.flatten(1, 2), token_c.flatten(1, 2), **prepare_kwargs
            )
        elif self.method in ("prope", "urope", "rayrope"):
            empty = {k: v[:, :0] for (k, v) in camera.items()}
            factors = prepare_geometry(
                camera,
                empty,
                image_size=h,
                patch_size=self.patch_size,
                special_tokens=0,
            )
            if self.method == "prope":
                factors = prepare_prope(factors, attention.head_dim, content.dtype)
            elif self.method == "urope":
                factors = prepare_urope(
                    factors,
                    attention.depths.reshape(4, -1)[:, 0],
                    attention.head_dim,
                    content.dtype,
                )
        for block in self.blocks:
            content = block(
                content, factors, checkpointing=self.checkpointing and self.training
            )
        return self.head(self.norm(content)).float().reshape(b, views, patches).mean(-1)
