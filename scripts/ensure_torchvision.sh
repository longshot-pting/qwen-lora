#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="${ENV_DIR:-${repo_root}/.venv}"
python_bin="${env_dir}/bin/python"

if [[ ! -x "${python_bin}" ]]; then
  echo "Missing ${python_bin}; run bash scripts/setup_env.sh first." >&2
  exit 1
fi

# Match both the public version and, for binary wheels, the CUDA build.
vision_version="$("${python_bin}" - <<'PY'
import torch

parts = torch.__version__.split("+")[0].split(".")
major, minor, patch = map(int, parts[:3])
vision_minor = {6: 21, 7: 22, 8: 23, 9: 24, 10: 25, 11: 26}.get(minor) if major == 2 else None
if vision_minor is None:
    raise SystemExit("Unsupported torch version for automatic torchvision matching")
print(f"0.{vision_minor}.{patch}")
PY
)"
if [[ -n "${TORCHVISION_VERSION:-}" && "${TORCHVISION_VERSION}" != "${vision_version}" ]]; then
  echo "TORCHVISION_VERSION=${TORCHVISION_VERSION} conflicts with installed torch; expected ${vision_version}." >&2
  exit 1
fi

check_vision() {
  EXPECTED_TORCHVISION="${vision_version}" "${python_bin}" - <<'PY'
import os
import torch
import torchvision
import qwen_vl_utils

expected = os.environ["EXPECTED_TORCHVISION"]
if torchvision.__version__.split("+")[0] != expected:
    raise SystemExit(f"torchvision {torchvision.__version__} does not match expected {expected}")
torch_build = torch.__version__.partition("+")[2]
vision_build = torchvision.__version__.partition("+")[2]
if torch_build.startswith("cu") and vision_build.startswith("cu") and torch_build != vision_build:
    raise SystemExit(f"CUDA wheel mismatch: torch {torch_build}, torchvision {vision_build}")
boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 1., 1.]])
scores = torch.tensor([0.9, 0.8])
assert torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0, 1]
print("torch", torch.__version__, "torchvision", torchvision.__version__, "qwen-vl-utils import OK")
PY
}

if check_vision >/dev/null 2>&1; then
  check_vision
  exit 0
fi

echo "torchvision is missing or incompatible; repairing for installed torch (vision ${vision_version})."
if [[ -n "${TORCHVISION_WHEEL:-}" ]]; then
  echo "Installing provided torchvision wheel: ${TORCHVISION_WHEEL}"
  "${python_bin}" -m pip install --force-reinstall --no-deps "${TORCHVISION_WHEEL}"
else
  if ! command -v c++ >/dev/null 2>&1; then
    echo "A C++ compiler is required to build torchvision without a PyTorch wheel index." >&2
    echo "Install g++ in the GPU container, or provide TORCHVISION_WHEEL=/path/to/matching.whl." >&2
    exit 1
  fi
  source_url="${TORCHVISION_SOURCE:-https://github.com/pytorch/vision/archive/refs/tags/v${vision_version}.tar.gz}"
  echo "Building torchvision ${vision_version} from source: ${source_url}"
  echo "Set TORCHVISION_WHEEL to a matching local wheel or direct wheel URL to skip GitHub and compilation."
  echo "This uses the existing torch and builds CPU image/ops extensions; CUDA training remains in torch."
  CUDA_VISIBLE_DEVICES=-1 FORCE_CUDA=0 TORCHVISION_USE_NVJPEG=0 BUILD_VERSION="${vision_version}" \
    "${python_bin}" -m pip install --force-reinstall --no-deps --no-build-isolation --no-cache-dir "${source_url}"
fi

check_vision
"${python_bin}" -m pip check
