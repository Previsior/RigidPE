"""Download and render the frozen Objaverse selection with Blender 3.2.2."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import urlretrieve

from tqdm import tqdm
from rigidpe.utils.config import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('download', 'render'))
    parser.add_argument('--root', type=Path, default=Path('data/objaverse'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--blender', default='blender')
    parser.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    parser.add_argument('--gpus', default='0', help='Comma-separated GPU IDs, one Blender worker per GPU.')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--limit', type=int, help='Process a prefix of the frozen selection.')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads(resolve_path('manifests/objaverse/render_assets.json', must_exist=True).read_text())
    objects = manifest['objects'][:args.limit]
    if args.action == 'download':
        def download(obj):
            path = root / obj['asset_path']
            if path.is_file() and path.stat().st_size == obj['asset_bytes']:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial')
            urlretrieve('https://huggingface.co/datasets/allenai/objaverse/resolve/main/' + obj['asset_path'], temporary)
            if temporary.stat().st_size != obj['asset_bytes']:
                raise RuntimeError(f'Incomplete asset: {obj["uid"]}')
            temporary.replace(path)
        with ThreadPoolExecutor(args.workers) as executor:
            for _ in tqdm(executor.map(download, objects), total=len(objects)):
                pass
        return
    version = subprocess.check_output([args.blender, '--version'], text=True).splitlines()[0]
    if '3.2.2' not in version:
        raise ValueError(f'The frozen rendering configuration uses Blender 3.2.2; found {version}')
    devices = args.gpus.split(',') if args.device == 'gpu' else [None] * args.workers
    renderer = Path(__file__).with_name('blender_render.py')
    def worker(index):
        env = dict(os.environ)
        if devices[index] is not None:
            env['CUDA_VISIBLE_DEVICES'] = devices[index]
        for obj in objects[index::len(devices)]:
            folder = root / 'renders' / obj['uid']
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'complete.json').is_file():
                continue
            spec = dict(config=manifest['config'], object=obj, root=str(root))
            spec['job_hash'] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            job = folder / 'job.json'
            job.write_text(json.dumps(spec))
            with (folder / 'render.log').open('w') as log:
                subprocess.run([args.blender, '--background', '--factory-startup', '--threads', str(args.threads),
                                '--python-exit-code', '1', '--python', str(renderer), '--', '--job', str(job),
                                '--device', args.device, '--backend', 'CUDA'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            job.unlink()
    with ThreadPoolExecutor(len(devices)) as executor:
        list(executor.map(worker, range(len(devices))))


if __name__ == '__main__':
    main()
