"""Bundle an existing FFmpeg installation and its shared libraries onto PFS.

The source must use relative $ORIGIN library paths (as conda-forge does).
Only glibc and the ELF loader are supplied by the Ubuntu task image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / ".cache/ffmpeg-runtime"
SYSTEM_LIBRARIES = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0",
                    "librt.so.1", "libresolv.so.2", "ld-linux-x86-64.so.2"}


def dependencies(program: Path, env: dict[str, str]) -> dict[str, Path]:
    output = subprocess.check_output(["/usr/bin/ldd", str(program)], text=True, env=env)
    if "not found" in output:
        raise RuntimeError(f"Unresolved dependencies for {program}:\n{output}")
    return {fields[0]: Path(os.path.normpath(fields[2]))
            for line in output.splitlines() if len(fields := line.split()) >= 3
            and fields[1] == "=>" and fields[2].startswith("/")}


def bundle(source: Path, output: Path) -> None:
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ffmpeg-runtime-", dir=output.parent) as temp:
        root = Path(temp) / "runtime"
        files = {}

        def install(path: Path, relative: Path) -> None:
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)  # Dereference symlinks outside PFS.
            files[str(relative)] = {
                "source": str(path),
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }

        for name in ("ffmpeg", "ffprobe"):
            program = source / "bin" / name
            install(program, Path("bin") / name)
            for soname, path in dependencies(program, env).items():
                if soname in SYSTEM_LIBRARIES:
                    continue
                relative = path.relative_to(source) if path.is_relative_to(source) else Path("lib") / soname
                install(path, relative)

        versions = {}
        for name in ("ffmpeg", "ffprobe"):
            program = root / "bin" / name
            for soname, path in dependencies(program, env).items():
                if soname not in SYSTEM_LIBRARIES and not path.is_relative_to(root):
                    raise RuntimeError(f"Bundle still depends on external library: {soname} => {path}")
            versions[name] = subprocess.check_output([str(program), "-version"], text=True, env=env).splitlines()[0]
        (root / "manifest.json").write_text(json.dumps({
            "source_prefix": str(source), "versions": versions,
            "system_libraries": sorted(SYSTEM_LIBRARIES), "files": files,
        }, ensure_ascii=False, indent=2) + "\n")
        root.rename(output)
    print(f"Bundled {len(files)} files in {output}")
    for version in versions.values():
        print(version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-prefix", type=Path,
                        help="Existing installation containing bin/ffmpeg, bin/ffprobe and lib/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.source_prefix is None:
        binary = shutil.which("ffmpeg")
        if binary is None:
            parser.error("Install ffmpeg and ffprobe first, or specify --source-prefix")
        args.source_prefix = Path(binary).resolve().parent.parent
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    bundle(args.source_prefix.resolve(), output)


if __name__ == "__main__":
    main()
