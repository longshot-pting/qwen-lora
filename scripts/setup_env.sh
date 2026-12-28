#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_dir="${ENV_DIR:-${repo_root}/.venv}"
python_bin="${PYTHON_BIN:-python3}"
dry_run="${DRY_RUN:-0}"
if [[ -n "${PROXY_URL:-}" ]]; then
  export PIP_PROXY="${PROXY_URL}"
  export HTTP_PROXY="${PROXY_URL}" HTTPS_PROXY="${PROXY_URL}" ALL_PROXY="${PROXY_URL}"
  export http_proxy="${PROXY_URL}" https_proxy="${PROXY_URL}" all_proxy="${PROXY_URL}"
fi

"${python_bin}" - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required for this dependency set")
print("Python", sys.version.split()[0])
PY

if [[ "${dry_run}" != 1 ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "CUDA device is not accessible in this container. Check GPU mounting before installing." >&2
    exit 1
  fi
  driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p' | tr -d ' ')"
else
  driver_version="${DRIVER_VERSION_PREVIEW:-}"
  if [[ -z "${driver_version}" && -r /proc/driver/nvidia/version ]]; then
    driver_version="$(sed -n 's/.*Kernel Module  \([0-9][0-9.]*\).*/\1/p' /proc/driver/nvidia/version | sed -n '1p')"
  fi
fi

if [[ ! "${driver_version}" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
  echo "Could not determine NVIDIA driver version. Use DRY_RUN=1 DRIVER_VERSION_PREVIEW=<version> for preview." >&2
  exit 1
fi

driver_major="${driver_version%%.*}"
if (( driver_major >= 560 )); then
  default_torch_version=2.10.0
elif (( driver_major >= 520 )); then
  default_torch_version=2.7.0
else
  echo "Driver ${driver_version} is too old for this setup." >&2
  exit 1
fi
torch_version="${TORCH_VERSION:-${default_torch_version}}"
if [[ "${USE_CN_MIRRORS:-0}" == 1 ]]; then
  export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
fi
pip_bin="${env_dir}/bin/python"

echo "Driver ${driver_version}; reuse CUDA PyTorch if available, otherwise install ${torch_version} from the regular pip index"
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  echo "Python package index: configured via PIP_INDEX_URL"
fi
if [[ -n "${PIP_PROXY:-}" ]]; then
  echo "pip proxy: configured via PIP_PROXY"
fi
if [[ "${dry_run}" == 1 ]]; then
  echo "${python_bin} -m venv --system-site-packages ${env_dir} if base Python has CUDA PyTorch; otherwise create isolated venv"
  echo "${pip_bin} -m pip install --upgrade pip setuptools wheel"
  echo "Reuse compatible CUDA torch, or ${pip_bin} -m pip install torch==${torch_version} via PIP_INDEX_URL"
  echo "${pip_bin} -m pip install -r ${repo_root}/requirements.txt --constraint ${env_dir}/torch-constraint.txt"
  echo "${repo_root}/scripts/ensure_torchvision.sh checks torchvision and builds it from source if needed"
  echo "${pip_bin} -m pip check; then verify torch.cuda.is_available() and allocate a CUDA tensor"
  exit 0
fi

if "${python_bin}" - <<'PY' >/dev/null 2>&1
import torch
assert torch.cuda.is_available()
assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 6)
PY
then
  echo "Reusing CUDA PyTorch from base Python"
  "${python_bin}" -m venv --system-site-packages "${env_dir}"
else
  "${python_bin}" -m venv "${env_dir}"
fi
"${pip_bin}" -m pip install --upgrade pip setuptools wheel
if ! "${pip_bin}" - <<'PY' >/dev/null 2>&1
import torch
assert torch.cuda.is_available()
assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 6)
PY
then
  echo "No usable CUDA PyTorch found; installing from the regular pip index"
  "${pip_bin}" -m pip install "torch==${torch_version}"
fi
if ! "${pip_bin}" - <<'PY' >/dev/null 2>&1
import torch
assert torch.cuda.is_available()
assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 6)
PY
then
  echo "PyTorch cannot use CUDA here. With driver ${driver_version}, use a GPU image with compatible PyTorch or provide a local wheel." >&2
  exit 1
fi
resolved_torch_version="$("${pip_bin}" -c 'import torch; print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${resolved_torch_version}" > "${env_dir}/torch-constraint.txt"
"${pip_bin}" -m pip install -r "${repo_root}/requirements.txt" --constraint "${env_dir}/torch-constraint.txt"
ENV_DIR="${env_dir}" bash "${repo_root}/scripts/ensure_torchvision.sh"
"${pip_bin}" -m pip check
"${pip_bin}" - <<'PY'
import torch
import torchvision
import transformers
import swift
import qwen_vl_utils

if not torch.cuda.is_available():
    raise SystemExit("PyTorch installed, but CUDA is unavailable; inspect driver and wheel selection")
tensor = torch.ones(1, device="cuda")
torch.cuda.synchronize()
print("torch", torch.__version__, "wheel CUDA", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("CUDA devices", torch.cuda.device_count(), "first device", torch.cuda.get_device_name(0))
print("CUDA tensor check", tensor.item())
print("transformers", transformers.__version__)
print("ms-swift", getattr(swift, "__version__", "installed"))
PY
echo "Environment ready: ${env_dir}"
