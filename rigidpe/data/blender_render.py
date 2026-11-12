"""One-object Cycles renderer. Invoke through prepare_objaverse.py."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import zlib

import bpy
from mathutils import Matrix, Vector


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configure_device(device, backend):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    if device == "cpu":
        scene.cycles.device = "CPU"
        names = ["CPU"]
    else:
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = backend
        preferences.get_devices()
        available = [entry for entry in preferences.devices if entry.type == backend]
        if not available:
            raise RuntimeError(f"No {backend} GPU visible; refusing CPU fallback")
        if len(available) != 1:
            raise RuntimeError(f"Expected exactly one GPU per worker, found {len(available)}; check device isolation")
        for entry in preferences.devices:
            entry.use = entry.type == backend
        scene.cycles.device = "GPU"
        names = [entry.name for entry in available]
    print("DEVICE " + json.dumps({"device": device, "backend": backend if device == "gpu" else None,
                                  "names": names, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), flush=True)
    return names


def bounds():
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and not obj.hide_render:
            evaluated = obj.evaluated_get(depsgraph)
            points.extend(evaluated.matrix_world @ Vector(corner) for corner in evaluated.bound_box)
    if not points or not all(math.isfinite(component) for point in points for component in point):
        raise RuntimeError("Asset contains no renderable mesh or has non-finite bounds")
    lower = Vector([min(point[axis] for point in points) for axis in range(3)])
    upper = Vector([max(point[axis] for point in points) for axis in range(3)])
    return lower, upper


def normalize(longest_edge):
    lower, upper = bounds()
    extent = max(upper - lower)
    if extent <= 1e-8:
        raise RuntimeError("Degenerate asset bounds")
    center = (lower + upper) * 0.5
    scale = longest_edge / extent
    # Left-multiply ALL root transforms, including their translations. Scaling
    # object.scale alone is incorrect for GLBs containing multiple offset roots.
    transform = Matrix.Scale(scale, 4) @ Matrix.Translation(-center)
    roots = [obj for obj in bpy.context.scene.objects if obj.parent is None]
    for obj in roots:
        obj.matrix_world = transform @ obj.matrix_world
    new_lower, new_upper = bounds()
    if abs(max(new_upper - new_lower) - longest_edge) > 1e-4:
        raise RuntimeError("Normalization did not produce the requested longest edge")
    if ((new_lower + new_upper) * 0.5).length > 1e-4:
        raise RuntimeError("Normalization did not center the object")
    return {"source_bbox_min": list(lower), "source_bbox_max": list(upper),
            "source_center": list(center), "scale": scale,
            "asset_to_world": [list(row) for row in transform],
            "bbox_min": list(new_lower), "bbox_max": list(new_upper)}


def setup_scene(config):
    scene = bpy.context.scene
    scene.frame_set(1)  # Freeze animation: camera views are not animation frames.
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = config["width"]
    scene.render.resolution_y = config["height"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    scene.render.use_file_extension = True
    # The mesh and lighting do not change across 70 views. Keep Cycles scene
    # data/BVH resident instead of rebuilding them for every camera position.
    scene.render.use_persistent_data = True
    scene.cycles.samples = config["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = config["denoising"]
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.use_animated_seed = False
    scene.camera = None
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    world = bpy.data.worlds.new("UniformWhiteEnvironment")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    background = world.node_tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = config["world_strength"]
    output = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(background.outputs["Background"], output.inputs["Surface"])

    # Standard maps linear white to output white; compositing white before a
    # Filmic transform would otherwise produce a gray rather than #ffffff backdrop.
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = config["view_transform"]
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.view_settings.use_curve_mapping = False
    scene.use_nodes = True
    nodes, links = scene.node_tree.nodes, scene.node_tree.links
    nodes.clear()
    layers = nodes.new("CompositorNodeRLayers")
    alpha_over = nodes.new("CompositorNodeAlphaOver")
    alpha_over.inputs[0].default_value = 1.0
    alpha_over.inputs[1].default_value = (*config["background_rgb"], 1.0)
    links.new(layers.outputs["Image"], alpha_over.inputs[2])
    composite = nodes.new("CompositorNodeComposite")
    links.new(alpha_over.outputs["Image"], composite.inputs["Image"])


def setup_camera(config):
    data = bpy.data.cameras.new("OrbitCamera")
    camera = bpy.data.objects.new("OrbitCamera", data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    data.type = "PERSP"
    data.lens = config["lens_mm"]
    data.sensor_width = config["sensor_width_mm"]
    data.sensor_fit = "HORIZONTAL"
    data.shift_x = data.shift_y = 0.0
    data.clip_start, data.clip_end = 0.01, 100.0
    data.dof.use_dof = False
    return camera


def valid_png(path, config):
    """Check dimensions, all PNG chunk CRCs, and the final IEND marker."""
    try:
        with path.open("rb") as file:
            file_size = os.fstat(file.fileno()).st_size
            if file.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            first = True
            has_data = False
            while True:
                header = file.read(8)
                if len(header) != 8:
                    return False
                size, kind = struct.unpack(">I4s", header)
                if size > file_size:
                    return False
                payload, crc = file.read(size), file.read(4)
                if len(payload) != size or len(crc) != 4:
                    return False
                if zlib.crc32(kind + payload) & 0xffffffff != struct.unpack(">I", crc)[0]:
                    return False
                if first:
                    if kind != b"IHDR" or size != 13:
                        return False
                    width, height, depth, color, _, _, _ = struct.unpack(">IIBBBBB", payload)
                    if (width, height, depth, color) != (config["width"], config["height"], 8, 2):
                        return False
                    first = False
                has_data = has_data or kind == b"IDAT"
                if kind == b"IEND":
                    return has_data and size == 0 and not file.read(1)
    except (OSError, struct.error):
        return False


def render(args, device_names):
    spec = json.loads(args.job.read_text(encoding="utf-8"))
    config, obj = spec["config"], spec["object"]
    root = Path(spec["root"])
    folder = root / "renders" / obj["uid"]
    asset = root / obj["asset_path"]
    if asset.stat().st_size != obj["asset_bytes"]:
        raise RuntimeError("Asset size has changed since the manifest was frozen")
    started = time.monotonic()
    setup_scene(config)
    bpy.ops.import_scene.gltf(filepath=str(asset), merge_vertices=True)
    # Keep mesh materials/textures; remove imported camera/light objects.
    for imported in list(bpy.context.scene.objects):
        if imported.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(imported, do_unlink=True)
    bpy.context.scene.frame_set(1)
    normalization = normalize(config["object_longest_edge"])
    camera = setup_camera(config)
    scene = bpy.context.scene
    # setup_scene does not alter the CPU/GPU choice from configure_device.
    focal = config["width"] * config["lens_mm"] / config["sensor_width_mm"]
    cx, cy = config["width"] / 2.0, config["height"] / 2.0
    elevation = math.radians(obj["elevation_deg"])
    distance = obj["distance"]
    gl_to_cv = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
    frames = []
    for index in range(config["num_frames"]):
        azimuth = 2.0 * math.pi * index / config["num_frames"]
        camera.location = (distance * math.cos(elevation) * math.cos(azimuth),
                           distance * math.cos(elevation) * math.sin(azimuth),
                           distance * math.sin(elevation))
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        seed = int(hashlib.sha256(f"{obj['object_seed']}:{index}".encode()).hexdigest()[:8], 16) % (2**31)
        scene.cycles.seed = seed
        final_path = folder / f"{index:03d}.png"
        if not valid_png(final_path, config):
            temporary = folder / f"{index:03d}.part.png"
            scene.render.filepath = str(temporary)
            bpy.ops.render.render(write_still=True)
            if not valid_png(temporary, config):
                raise RuntimeError(f"Incomplete or invalid rendered PNG: {temporary}")
            temporary.replace(final_path)
        c2w = camera.matrix_world @ gl_to_cv
        frames.append({"file_path": final_path.name, "frame_index": index,
                       "azimuth_deg": math.degrees(azimuth), "elevation_deg": obj["elevation_deg"],
                       "distance": distance, "fx": focal, "fy": focal, "cx": cx, "cy": cy,
                       "c2w": [list(row) for row in c2w],
                       "w2c": [list(row) for row in c2w.inverted()], "render_seed": seed})
        print(f"FRAME {obj['uid']} {index+1}/{config['num_frames']}", flush=True)
    metadata = {"scene_name": obj["uid"], "width": config["width"], "height": config["height"],
                "camera_convention": "OpenCV: +X right, +Y down, +Z forward; world Blender Z-up",
                "pixel_convention": "pixel centers at (x+0.5,y+0.5); principal point (W/2,H/2)",
                "normalization": normalization, "config": config, "job_hash": spec["job_hash"],
                "object": obj, "frames": frames}
    write_json(folder / "opencv_cameras.json", metadata)
    write_json(folder / "complete.json", {
        "uid": obj["uid"], "job_hash": spec["job_hash"], "num_frames": len(frames),
        "image_bytes": [(folder / frame["file_path"]).stat().st_size for frame in frames],
        "blender_version": bpy.app.version_string, "device": args.device, "device_names": device_names,
        "elapsed_seconds": time.monotonic() - started,
    })
    print(f"COMPLETE {obj['uid']} {len(frames)} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--backend", choices=["CUDA", "OPTIX"], default="CUDA")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    names = configure_device(args.device, args.backend)
    if args.probe:
        # Enumeration alone does not prove an older Blender can execute kernels
        # on the installed GPU/driver (notably new datacenter GPUs such as H200).
        scene = bpy.context.scene
        scene.render.resolution_x = scene.render.resolution_y = 32
        scene.render.resolution_percentage = 100
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        bpy.ops.render.render(write_still=False)
        print("DEVICE_RENDER_OK", flush=True)
        return
    if args.job is None:
        parser.error("--job is required unless --probe is used")
    render(args, names)


if __name__ == "__main__":
    main()
