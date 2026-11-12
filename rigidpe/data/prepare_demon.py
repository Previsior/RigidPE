"""Convert the three DeMoN depth datasets using the UniMatch preprocessing."""
from __future__ import annotations
import argparse
from io import BytesIO
from pathlib import Path
import shutil

import h5py
from lz4.block import decompress
import numpy as np
from PIL import Image
from tqdm import tqdm

# Invalid sequences excluded by the UniMatch conversion.
EXCLUDED = {'sun3d_train_1.6m_to_infm': {7}, 'sun3d_train_0.4m_to_0.8m': {15},
            'scenes11_train': {2758, 4691, 7023, 11157, 17168, 19595}}


def convert(path, output):
    name = path.stem
    scale = 0.4 if name.startswith('scenes11_') else 1.0
    with h5py.File(path, 'r') as source:
        for index, key in enumerate(tqdm(source, desc=name)):
            if index in EXCLUDED.get(name, set()):
                continue
            folder = output / f'{name}_{index:05d}'
            folder.mkdir(parents=True, exist_ok=True)
            poses = []
            frames = source[key]['frames']['t0']
            for frame_index, frame_key in enumerate(frames):
                frame = frames[frame_key]
                camera = frame['camera'][...]
                if frame_index == 0:
                    intrinsics = np.array([[camera[0], 0, camera[3]], [0, camera[1], camera[4]], [0, 0, 1]])
                poses.append([[camera[5], camera[8], camera[11], camera[14] * scale],
                              [camera[6], camera[9], camera[12], camera[15] * scale],
                              [camera[7], camera[10], camera[13], camera[16] * scale]])
                dataset = frame['depth']
                height, width = dataset.attrs['extents']
                depth = np.frombuffer(decompress(dataset[...].tobytes(), int(height * width * 2)), dtype=np.float16)
                np.save(folder / f'{frame_index:04d}.npy', depth.astype(np.float32).reshape(height, width) * scale)
                with Image.open(BytesIO(frame['image'][...].tobytes())) as image:
                    image.convert('RGB').save(folder / f'{frame_index:04d}.jpg', quality=75)
            if len(poses) < 2:
                shutil.rmtree(folder)
                continue
            np.savetxt(folder / 'cam.txt', intrinsics)
            np.savetxt(folder / 'poses.txt', np.asarray(poses).reshape(-1, 12), fmt='%.6e')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=Path('data/demon/raw'))
    parser.add_argument('--output', type=Path, default=Path('data/demon'))
    args = parser.parse_args()
    for split, source_folder in (('train', 'traindata'), ('test', 'testdata')):
        files = sorted((args.raw_root / source_folder).glob('*.h5'))
        files = [p for p in files if p.name.startswith(('rgbd', 'sun3d', 'scenes11'))]
        if not files:
            raise FileNotFoundError(f'No DeMoN HDF5 files in {args.raw_root / source_folder}')
        for path in files:
            convert(path, args.output / split)


if __name__ == '__main__':
    main()
