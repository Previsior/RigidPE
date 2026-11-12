"""Download the initialization and perceptual-network weights before training."""

import argparse
from pathlib import Path
from urllib.request import urlretrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()
    files = {
        "dinov2_vitb14_reg4_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
        "imagenet-vgg-verydeep-19.mat": "https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat",
        "gmflow-scale1-things-e9887eda.pth": "https://s3.eu-central-1.amazonaws.com/avg-projects/unimatch/pretrained/gmflow-scale1-things-e9887eda.pth",
        "torch/hub/checkpoints/vgg16-397923af.pth": "https://download.pytorch.org/models/vgg16-397923af.pth",
    }
    for name, url in files.items():
        path = args.output / name
        if path.is_file():
            print(f"Found {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        print(f"Downloading {name}", flush=True)
        urlretrieve(url, temporary)
        temporary.replace(path)


if __name__ == "__main__":
    main()
