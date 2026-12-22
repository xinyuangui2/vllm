# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build and load the CUDA extensions of the batch-invariant kernels."""

import fcntl
import glob
import hashlib
import importlib.util
import os
from pathlib import Path
from types import ModuleType


def _load_so(name: str, so_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, so_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_bi_extension(
    name: str,
    module_file: str,
    *,
    cpp_sources: str = "",
    cuda_sources: str = "",
    sources: list[str] | None = None,
    extra_cuda_cflags: list[str] | None = None,
    extra_ldflags: list[str] | None = None,
) -> ModuleType:
    """Return the extension `name`, compiling it on first use.

    A prebuilt `<name>*.so` next to `module_file` is loaded as is. Otherwise the
    build goes to a directory under `VLLM_CACHE_ROOT` named by a hash of the
    sources and flags, so an edited kernel never loads an old binary. A file lock
    lets one process build while the others wait and load the result.

    Pass either `sources` (file paths) or `cpp_sources` / `cuda_sources` (text).
    """
    prebuilt = sorted(
        glob.glob(str(Path(module_file).resolve().parent / f"{name}*.so"))
    )
    if prebuilt:
        return _load_so(name, prebuilt[0])

    from torch.utils.cpp_extension import load, load_inline

    cuda_cflags = list(extra_cuda_cflags or [])
    ldflags = list(extra_ldflags or [])
    digest = hashlib.sha256()
    for part in (
        cpp_sources,
        cuda_sources,
        *(Path(path).read_text() for path in sources or []),
        *cuda_cflags,
        *ldflags,
    ):
        digest.update(part.encode())
        digest.update(b"\0")

    cache_root = os.environ.get("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
    build_dir = os.path.join(cache_root, f"{name}-{digest.hexdigest()[:16]}")
    os.makedirs(build_dir, exist_ok=True)
    with open(os.path.join(build_dir, ".build.lock"), "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        built = sorted(glob.glob(os.path.join(build_dir, f"{name}*.so")))
        if built:
            return _load_so(name, built[0])
        common = dict(
            name=name,
            extra_cflags=["-O3"],
            extra_cuda_cflags=cuda_cflags,
            extra_ldflags=ldflags,
            build_directory=build_dir,
            verbose=False,
        )
        if sources:
            return load(sources=sources, **common)
        return load_inline(cpp_sources=cpp_sources, cuda_sources=cuda_sources, **common)
