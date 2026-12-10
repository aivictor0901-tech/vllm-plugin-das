"""Compile optional Step5 native kernels once per source/runtime combination.

Initialization only: never compile or load extensions during HIP graph capture.
The packaged builders preserve the qualified kernel code and compiler flags.
"""
import functools
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig
import time

logger = logging.getLogger(__name__)
_BUILD_DIR = Path(__file__).with_name("_native_build")
_KERNEL_SOURCE = Path(__file__).resolve().parents[3] / "csrc" / "step5_owner_add_norm_kernel.cu"
_MODULES = {
    "owner_add_norm": ("step5_owner_add_norm_vector", "build_step5_owner_add_norm.py", ("run",)),
    "rs_norm": ("step5_rs_norm_mode_boundary", "build_step5_rs_norm_mode_boundary.py", ("run",)),
    "rs_slots": ("step5_rs_slots", "build_step5_rs_slots.py", ("run",)),
    "owner_gather_release": ("step5_owner_gather_release", "build_step5_owner_gather_release.py", ("run", "run_two")),
}

@functools.lru_cache(maxsize=1)
def _runtime_info():
    import torch
    from aiter.jit import core
    compiler = shutil.which("aicc") or shutil.which("hipcc")
    if compiler is None:
        raise RuntimeError("Step5 native build requires aicc or hipcc in PATH")
    version = subprocess.check_output([compiler, "--version"], text=True, timeout=20)
    source = Path(core.AITER_CSRC_DIR)
    digest = hashlib.sha256()
    # These extensions access the private AITER C++ object layout.
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix in {".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".hip"}:
            digest.update(str(path.relative_to(source)).encode())
            digest.update(path.read_bytes())
    digest.update(Path(core.__file__).read_bytes())
    return dict(torch=str(torch.__version__), hip=torch.version.hip,
                python=sys.version, abi=sysconfig.get_config_var("SOABI"),
                cxx11abi=getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", None),
                compiler=str(Path(compiler).resolve()), compiler_version=version,
                aiter_sources=digest.hexdigest())

@functools.lru_cache(maxsize=16)
def _build_info(kind, arch):
    name, builder_name, _ = _MODULES[kind]
    builder = _BUILD_DIR / builder_name
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in (builder, _KERNEL_SOURCE):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    info = dict(_runtime_info(), name=name, arch=arch,
                sources=digest.hexdigest())
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return key, info, builder


def _load(path, name, entry_points):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for entry in entry_points:
        if not callable(getattr(module, entry, None)):
            raise RuntimeError(f"{path} has no {entry} entry point")
    return module


def _cached_load(root, key, info, builder, entry_points, timeout=900):
    import fcntl
    name = info["name"]
    work = root / name / key
    work.mkdir(parents=True, exist_ok=True)
    extension = work / "jit" / (name + ".so")
    marker = work / "ready.json"
    with (work / "build.lock").open("a") as lock:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Step5 native build lock timed out: {work}")
                time.sleep(0.2)
        if marker.is_file() and extension.is_file():
            try:
                saved = json.loads(marker.read_text())
                valid = (saved["build"] == info and saved["sha256"] ==
                         hashlib.sha256(extension.read_bytes()).hexdigest())
                if valid:
                    module = _load(extension, name, entry_points)
                    logger.info("Step5 native cache hit: %s", extension)
                    return module
            except Exception:
                logger.warning("Invalid Step5 native cache: %s", work, exc_info=True)
        marker.unlink(missing_ok=True)
        extension.unlink(missing_ok=True)
        env = dict(os.environ, GPU_ARCHS=info["arch"], AITER_JIT_DIR=str(work / "jit"))
        env.setdefault("MAX_JOBS", "2")
        log_path = work / "build.log"
        logger.info("Building Step5 %s; log: %s", name, log_path)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, str(builder), "--output-dir", str(work)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise TimeoutError(f"Step5 {name} build timed out; see {log_path}")
        if returncode or not extension.is_file():
            raise RuntimeError(f"Step5 {name} build failed; see {log_path}")
        module = _load(extension, name, entry_points)
        temp = marker.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(build=info, sha256=hashlib.sha256(
            extension.read_bytes()).hexdigest()), indent=2))
        temp.replace(marker)
        logger.info("Step5 native build ready: %s", extension)
        return module


@functools.lru_cache(maxsize=16)
def _initialize(kind, arch, root):
    key, info, builder = _build_info(kind, arch)
    return _cached_load(Path(root), key, info, builder, _MODULES[kind][2])


def load_step5_native(kind):
    import torch
    if kind not in _MODULES:
        raise ValueError(f"Unknown Step5 native module: {kind}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Step5 native modules must initialize before graph capture")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    root = Path(os.environ.get("HCU_STEP5_NATIVE_CACHE_DIR",
                               f"/tmp/step5-native-cache-{os.getuid()}"))
    return _initialize(kind, arch, str(root.expanduser().resolve()))
