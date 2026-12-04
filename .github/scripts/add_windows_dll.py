#!/usr/bin/env python3
"""Place the ONNX Runtime DirectML dependency next to the packaged executable."""

import sys
import zipfile
from pathlib import Path, PurePosixPath

def main() -> None:
    archive, dll = map(Path, sys.argv[1:])
    if not dll.is_file():
        raise SystemExit(f"Required ONNX Runtime library missing: {dll}")
    with zipfile.ZipFile(archive, "a") as bundle:
        executables = [PurePosixPath(name) for name in bundle.namelist() if name.endswith("/crustytts.exe") or name == "crustytts.exe"]
        if len(executables) != 1:
            raise SystemExit(f"Expected one packaged executable, found {len(executables)}")
        destination = str(executables[0].parent / dll.name)
        if destination in bundle.namelist():
            raise SystemExit(f"Library already in archive: {destination}")
        bundle.write(dll, destination, compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    main()
