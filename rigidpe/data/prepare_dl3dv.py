"""Link the fixed DL3DV evaluation images and install their camera metadata."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from rigidpe.utils.config import resolve_path, dump_json_atomic


def _install_symlink(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        raise RuntimeError(f'Refusing to replace mismatched symlink: {destination}')
    if destination.exists():
        raise RuntimeError(f'Refusing to replace existing file: {destination}')
    destination.symlink_to(os.path.relpath(source, destination.parent))

def _index_local_scenes(root: Path) -> dict[str, Path]:
    scenes: dict[str, Path] = {}
    for batch in sorted(root.iterdir()):
        if not batch.is_dir():
            continue
        for scene in batch.iterdir():
            if not scene.is_dir():
                continue
            if scene.name in scenes:
                raise RuntimeError(f'Duplicate local scene name: {scene.name}')
            scenes[scene.name] = scene
    return scenes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='data/dl3dv/DL3DV-10K-480P')
    parser.add_argument('--output',default='data/dl3dv/dl3dv_benchmark_distorted_8x4')
    args=parser.parse_args()
    scenes=_index_local_scenes(resolve_path(args.root,must_exist=True))
    cameras=json.loads(resolve_path('manifests/dl3dv/benchmark_cameras.json',must_exist=True).read_text())
    destination=resolve_path(args.output)
    missing=set(cameras)-set(scenes)
    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} benchmark scenes: {sorted(missing)}')
    count=0
    for name,metadata in cameras.items():
        for frame in metadata['frames']:
            source=scenes[name]/'images_8'/frame['source_frame_name']
            if not source.is_file():
                raise FileNotFoundError(source)
            _install_symlink(source,destination/name/frame['file_path'])
            count+=1
        dump_json_atomic(metadata,destination/name/'opencv_cameras.json')
    print(f'Prepared {len(cameras)} scenes and {count} images at {destination}')

if __name__=='__main__':
    main()
