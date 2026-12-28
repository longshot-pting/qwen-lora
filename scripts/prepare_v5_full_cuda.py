"""Stage NVIDIA's CUDA 11.8 compiler and runtime on the shared training volume."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory


VERSION = '11.8.89'
OUTPUT = Path(__file__).resolve().parents[1] / '.cache' / 'cuda-11.8'
# NVIDIA compute/cuda/redist/redistrib_11.8.0.json, linux-x86_64
PACKAGES = {
    'cuda_nvcc': '7ee8450dbcc16e9fe5d2a7b567d6dec220c5894a94ac6640459e06231e3b39a5',
    'cuda_cudart': '56129e0c42df03ecb50a7bb23fc3285fa39af1a818f8826b183cf793529098bb',
}


def prepare(archive_dir):
    if OUTPUT.exists():
        subprocess.run([OUTPUT / 'bin/nvcc', '--version'], check=True)
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent, prefix='.cuda-11.8-') as tmp:
        stage = Path(tmp)
        toolkit = stage / 'toolkit'
        for component, digest in PACKAGES.items():
            name = f'{component}-linux-x86_64-{VERSION}-archive'
            archive = (archive_dir or stage) / f'{name}.tar.xz'
            if archive_dir is None:
                url = f'https://developer.download.nvidia.com/compute/cuda/redist/{component}/linux-x86_64/{archive.name}'
                subprocess.run(['curl', '-fLSs', '--retry', '2', '-o', archive, url], check=True)
            with archive.open('rb') as stream:
                if hashlib.sha256(stream.read()).hexdigest() != digest:
                    raise ValueError(f'SHA-256 mismatch for {archive}')
            with tarfile.open(archive) as package:
                package.extractall(stage, filter='data')
            shutil.copytree(stage / name, toolkit, dirs_exist_ok=True, symlinks=True)
        (toolkit / 'lib64').symlink_to('lib', target_is_directory=True)
        subprocess.run([toolkit / 'bin/nvcc', '--version'], check=True)
        toolkit.rename(OUTPUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, help='Use already downloaded NVIDIA redist archives')
    prepare(parser.parse_args().archive_dir)
