#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
private_root="$repo_root/.lark-cli-local"

umask 077
mkdir -p "$private_root/config" "$private_root/data" "$private_root/logs"

export LARKSUITE_CLI_CONFIG_DIR="$private_root/config"
export LARKSUITE_CLI_DATA_DIR="$private_root/data"
export LARKSUITE_CLI_LOG_DIR="$private_root/logs"

lark_cli_bin="${LARK_CLI_BIN:-}"
if [[ -z "$lark_cli_bin" ]]; then
  lark_cli_bin="$(command -v lark-cli || true)"
fi
if [[ -z "$lark_cli_bin" && -x "$repo_root/../bin/lark-cli" ]]; then
  lark_cli_bin="$repo_root/../bin/lark-cli"
fi
if [[ -z "$lark_cli_bin" || ! -x "$lark_cli_bin" ]]; then
  echo 'Install lark-cli or set LARK_CLI_BIN to its executable path.' >&2
  exit 127
fi

cd "$repo_root"
exec "$lark_cli_bin" "$@"
