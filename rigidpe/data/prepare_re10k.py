"""Convert pixelSplat-format RE10K shards without re-encoding their images."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm


def convert_shard(job):
    shard, output_root, split = job
    root = Path(output_root)
    metadata_dir = root / split / 'metadata'
    metadata_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for scene in torch.load(shard, map_location='cpu', weights_only=False):
        name = str(scene['key'])
        destination = metadata_dir / f'{name}.json'
        if destination.exists():
            continue
        if len(scene['images']) != len(scene['cameras']):
            raise ValueError(f'Image/camera count mismatch: {name}')
        records = []
        for index, (encoded, camera) in enumerate(zip(scene['images'], scene['cameras'])):
            payload = bytes(encoded) if isinstance(encoded, (bytes, bytearray)) else np.asarray(encoded, dtype=np.uint8).tobytes()
            with Image.open(BytesIO(payload)) as image:
                width, height = image.size
                if image.format not in {'JPEG', 'PNG'}:
                    raise ValueError(f'Unsupported image encoding in {name}: {image.format}')
                suffix = '.jpg' if image.format == 'JPEG' else '.png'
            relative = Path(split) / 'images' / name / f'{index:05d}{suffix}'
            image_path = root / relative
            image_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = image_path.with_suffix(image_path.suffix + '.partial')
            temporary.write_bytes(payload)
            temporary.replace(image_path)
            pose = np.asarray(camera, dtype=np.float64).reshape(-1)
            w2c = np.eye(4)
            w2c[:3] = pose[6:18].reshape(3, 4)
            records.append(dict(image_path=relative.as_posix(),
                                fxfycxcy=(pose[:4] * [width, height, width, height]).tolist(),
                                w2c=w2c.tolist()))
        temporary = destination.with_suffix('.json.partial')
        temporary.write_text(json.dumps(dict(scene_name=name, frames=records)))
        temporary.replace(destination)
        written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=Path('data/re10k/raw'))
    parser.add_argument('--output', type=Path, default=Path('data/re10k/original'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--download', action='store_true', help='Download the pixelSplat-format shards from Hugging Face first.')
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download('lhmd/re10k_torch', repo_type='dataset',
                          local_dir=args.raw_root, allow_patterns=['train/*', 'test/*'],
                          max_workers=args.workers)
    for split in ('train', 'test'):
        shards = sorted((args.raw_root / split).glob('*.torch'))
        if not shards:
            raise FileNotFoundError(f'No {split}/*.torch shards in {args.raw_root}')
        jobs = [(str(shard), str(args.output.resolve()), split) for shard in shards]
        with ProcessPoolExecutor(args.workers) as executor:
            for _ in tqdm(executor.map(convert_shard, jobs), total=len(jobs), desc=split):
                pass
        names = sorted(p.stem for p in (args.output / split / 'metadata').glob('*.json'))
        (args.output / split / 'full_list.txt').write_text('\n'.join(names) + '\n')


if __name__ == '__main__':
    main()
