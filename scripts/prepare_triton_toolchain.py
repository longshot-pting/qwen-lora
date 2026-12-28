"""Package the development machine's Ubuntu C toolchain for Triton in a training pod."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / ".cache/triton-toolchain"
SYSTEM_GCC = Path("/usr/bin/gcc")


def install(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def bundle(output: Path) -> None:
    machine = subprocess.check_output([SYSTEM_GCC, "-dumpmachine"], text=True).strip()
    if machine != "x86_64-linux-gnu":
        raise ValueError(f"Expected the x86-64 Ubuntu toolchain, got {machine}")
    programs = {"gcc": SYSTEM_GCC, "as": Path(f"/usr/bin/{machine}-as"), "ld": Path(f"/usr/bin/{machine}-ld")}
    for name in ("cc1", "collect2"):
        programs[name] = Path(subprocess.check_output([SYSTEM_GCC, f"-print-prog-name={name}"], text=True).strip())
    gcc_lib = Path(subprocess.check_output([SYSTEM_GCC, "-print-file-name=libgcc.a"], text=True).strip()).parent
    header_files = subprocess.check_output(
        ["dpkg-query", "-L", "libc6-dev:amd64", "linux-libc-dev:amd64"], text=True).splitlines()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".triton-toolchain-", dir=output.parent) as temp:
        root = Path(temp) / "toolchain"
        for name, source in programs.items():
            install(source, root / "bin" / name)
            libraries = subprocess.check_output(["ldd", source], text=True).splitlines()
            for line in libraries:
                fields = line.split()
                if len(fields) == 4 and fields[1] == "=>" and fields[0] not in {"libc.so.6", "libm.so.6"}:
                    install(Path(fields[2]), root / "lib/deps" / fields[0])
        for name in ("crtbeginS.o", "crtendS.o", "libgcc.a", "libgcc_s.so"):
            install(gcc_lib / name, root / "lib/gcc" / name)
        shutil.copytree(gcc_lib / "include", root / "lib/gcc/include")

        sysroot = root / "sysroot"
        for name in header_files:
            source = Path(name)
            if source.is_relative_to("/usr/include") and source.is_file():
                install(source, sysroot / source.relative_to("/"))
        system_libs = Path("/usr/lib") / machine
        for name in ("libc.so", "libc.so.6", "libc_nonshared.a", "crti.o", "crtn.o", "libgcc_s.so.1",
                     "ld-linux-x86-64.so.2"):
            path = system_libs / name
            install(path, sysroot / path.relative_to("/"))
        (sysroot / "lib").symlink_to("usr/lib", target_is_directory=True)
        (sysroot / "lib64").mkdir()
        (sysroot / "lib64/ld-linux-x86-64.so.2").symlink_to(f"../usr/lib/{machine}/ld-linux-x86-64.so.2")

        wrapper = root / "bin/cc"
        wrapper.write_text(
            """#!/bin/bash
set -euo pipefail
root=$(cd "${BASH_SOURCE[0]%/*}/.." && pwd)
sysroot="$root/sysroot"
system="$sysroot/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$root/lib/deps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
args=()
for arg in "$@"; do
    # NVIDIA driver mounts may provide only the versioned libcuda soname.
    if [[ "$arg" == -lcuda ]]; then
        arg=-l:libcuda.so.1
    fi
    args+=("$arg")
done
exec "$root/bin/gcc" --sysroot="$sysroot" -B"$root/bin/" -B"$root/lib/gcc/" -B"$system/" \\
    -fno-use-linker-plugin -nostdinc \\
    -isystem "$root/lib/gcc/include" -isystem "$sysroot/usr/include/x86_64-linux-gnu" \\
    -isystem "$sysroot/usr/include" "${args[@]}"
""", encoding="utf-8")
        wrapper.chmod(0o755)
        subprocess.run([wrapper, "-shared", "-fPIC", "-x", "c", "-", "-o", Path(temp) / "probe.so"],
                       input="#include <stdio.h>\nint probe(void) { return EOF; }\n", text=True, check=True,
                       env={"PATH": "/nonexistent"})
        root.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    bundle(output)
    print(output / "bin/cc")


if __name__ == "__main__":
    main()
