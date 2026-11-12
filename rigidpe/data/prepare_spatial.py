"""Prepare scene splits and paired 5/9/17-view manifests from existing DL3DV metadata."""
from __future__ import annotations
import argparse
import json
import random
from rigidpe.data.re10k import _mixed_seed
from rigidpe.spatial.config import fingerprint, load_config, protocol_config
from rigidpe.spatial.data import load_manifest, sample_group
from rigidpe.utils.config import dump_json_atomic, resolve_path

def prepare(cfg):
    path = resolve_path(cfg.data.manifest)
    if path.exists():
        result = load_manifest(cfg)
        print(f'Reusing matching manifest: {path}', flush=True)
        return result
    root = resolve_path(cfg.data.root, must_exist=True)
    split = json.loads(resolve_path(cfg.data.split_manifest, must_exist=True).read_text())
    train = json.loads(resolve_path(cfg.data.train_catalog, must_exist=True).read_text())['scenes']
    test = json.loads(resolve_path(cfg.data.test_catalog, must_exist=True).read_text())['samples']
    catalog = {}
    for row in train + test:
        record = {k: row[k] for k in ('scene_name', 'scene_relpath', 'num_frames')}
        if record['scene_name'] in catalog and record != catalog[record['scene_name']]:
            raise ValueError('Conflicting scene records')
        catalog[record['scene_name']] = record
    (source_train, source_test) = (set(split['train_scene_names']), set(split['test_scene_names']))
    if source_train & source_test or source_train | source_test != set(catalog):
        raise ValueError('Catalogs must exactly match the disjoint source split')
    (eligible, excluded) = ([], [])
    seed = int(cfg.data.sampling.seed)
    for (index, name) in enumerate(sorted(catalog)):
        record = catalog[name]
        if record['num_frames'] <= cfg.data.sampling.max_window_span:
            excluded.append(dict(scene_name=name, reason='short_scene'))
            continue
        metadata = json.loads((root / record['scene_relpath'] / 'transforms.json').read_text())
        if len(metadata['frames']) != record['num_frames']:
            raise ValueError(f'Stale frame count: {name}')
        try:
            sample_group(metadata, cfg, random.Random(_mixed_seed(seed, index, 1128809795)))
        except ValueError as error:
            excluded.append(dict(scene_name=name, reason=str(error)))
            continue
        eligible.append(record)
        if (index + 1) % 1000 == 0:
            print(f'Checked {index + 1}/{len(catalog)} scenes', flush=True)
    candidates = [r for r in eligible if r['scene_name'] in source_train]
    if len(candidates) <= cfg.data.validation_scenes:
        raise ValueError('Not enough eligible training scenes for validation split')
    val_names = set(random.Random(_mixed_seed(seed, 1397771337)).sample([r['scene_name'] for r in candidates], cfg.data.validation_scenes))
    records = dict(train=[r for r in candidates if r['scene_name'] not in val_names], validation=[r for r in candidates if r['scene_name'] in val_names], test=[r for r in eligible if r['scene_name'] in source_test])
    groups = {}
    for (subset, per_scene) in (('validation', cfg.data.validation_groups_per_scene), ('test', cfg.data.test_groups_per_scene)):
        groups[subset] = []
        for (index, record) in enumerate(records[subset]):
            metadata = json.loads((root / record['scene_relpath'] / 'transforms.json').read_text())
            for repeat in range(per_scene):
                rng = random.Random(_mixed_seed(seed, 5652812 if subset == 'validation' else 1413829460, index, repeat))
                group = sample_group(metadata, cfg, rng)
                group.update(scene_index=index, sample_id=f"{subset}_{record['scene_name']}_{repeat:02d}")
                groups[subset].append(group)
    payload = dict(protocol=protocol_config(cfg), records=records, groups=groups, excluded=excluded, source_split_fingerprint=fingerprint(split))
    payload['fingerprint'] = fingerprint(payload)
    dump_json_atomic(payload, path)
    print(f'Wrote {path}', flush=True)
    return payload

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/spatial/rigidpe_spatial_dl3dv.yaml')
    parser.add_argument('--set', nargs='*', default=[])
    args = parser.parse_args()
    payload = prepare(load_config(args.config, args.set))
    print(json.dumps(dict(scenes={s: len(v) for (s, v) in payload['records'].items()}, groups_per_view_count={s: len(v) for (s, v) in payload['groups'].items()}, excluded_scenes=len(payload['excluded']), fingerprint=payload['fingerprint']), indent=2))
if __name__ == '__main__':
    main()
