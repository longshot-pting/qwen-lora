#!/usr/bin/env bash
# Source before starting episode workers; keep bundled libraries out of PyTorch.
ffmpeg_repo_root="$(cd "${BASH_SOURCE[0]%/*}/.." && pwd)"
ffmpeg_bin_dir="${FFMPEG_BIN_DIR:-$ffmpeg_repo_root/.cache/ffmpeg-runtime/bin}"
if [[ -n "${FFMPEG_BIN_DIR:-}" || -d "$ffmpeg_bin_dir" ]]; then
  for ffmpeg_tool in ffmpeg ffprobe; do
    if [[ ! -x "$ffmpeg_bin_dir/$ffmpeg_tool" ]]; then
      echo "Missing executable: $ffmpeg_bin_dir/$ffmpeg_tool" >&2
      return 1
    fi
  done
  export PATH="$ffmpeg_bin_dir:$PATH"
fi
for ffmpeg_tool in ffmpeg ffprobe; do
  if ! ffmpeg_version="$("$ffmpeg_tool" -version 2>&1)"; then
    echo "$ffmpeg_tool is unavailable or cannot load its libraries: $ffmpeg_version" >&2
    echo 'Prepare the shared runtime: python3 scripts/prepare_ffmpeg_runtime.py --source-prefix /path/to/ffmpeg-prefix' >&2
    return 1
  fi
  printf '%s: %s\n' "$(command -v "$ffmpeg_tool")" "${ffmpeg_version%%$'\n'*}"
done
unset ffmpeg_repo_root ffmpeg_bin_dir ffmpeg_tool ffmpeg_version
