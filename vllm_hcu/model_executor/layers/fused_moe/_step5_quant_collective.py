"""Build and cache the Step5 INT8 collective during model initialization."""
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
NAME = "step5_quant_collective"

@functools.lru_cache(maxsize=1)
def _build_info():
    import torch
    from aiter.jit import core
    compiler = shutil.which("aicc") or shutil.which("hipcc")
    if not compiler:
        raise RuntimeError("HIP compiler (aicc/hipcc) is unavailable")
    version = subprocess.check_output([compiler, "--version"], text=True, timeout=20)
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    builder = Path(__file__).with_name("_step5_quant_collective_build.py")
    digest = hashlib.sha256(builder.read_bytes())
    digest.update(Path(__file__).read_bytes())
    # The extension accesses AITER's private C++ object layout.
    source = Path(core.AITER_CSRC_DIR)
    for p in sorted(source.rglob("*")):
        if p.is_file() and p.suffix in {".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu", ".hip"}:
            digest.update(str(p.relative_to(source)).encode())
            digest.update(p.read_bytes())
    digest.update(Path(core.__file__).read_bytes())
    info = dict(torch=torch.__version__, hip=torch.version.hip,
                abi=sysconfig.get_config_var("SOABI"), arch=arch,
                cxx11abi=getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", None),
                compiler=str(Path(compiler).resolve()), compiler_version=version,
                sources=digest.hexdigest(), python=sys.version)
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return key, info, builder

def _load(path):
    spec = importlib.util.spec_from_file_location(NAME, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "quant_gather", None)):
        raise RuntimeError("cached extension has no quant_gather entry point")
    return module

def _cached_load(root, key, info, builder, timeout=900):
    import fcntl
    work = root / key
    work.mkdir(parents=True, exist_ok=True)
    extension = work / "jit" / (NAME + ".so")
    marker = work / "ready.json"
    with (work / "build.lock").open("a") as lock:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for native build lock: {work}")
                time.sleep(0.2)
        if marker.exists() and extension.exists():
            try:
                module = _load(extension)
                logger.info("Step5 quantized AllGather cache hit: %s", extension)
                return module
            except Exception:
                logger.warning("Invalid Step5 AllGather cache; rebuilding %s", work, exc_info=True)
        marker.unlink(missing_ok=True)
        extension.unlink(missing_ok=True)
        env = dict(os.environ, GPU_ARCHS=info["arch"], AITER_JIT_DIR=str(work / "jit"))
        env.setdefault("MAX_JOBS", "2")
        log_path = work / "build.log"
        logger.info("Building Step5 quantized AllGather; log: %s", log_path)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, str(builder), "--output-dir", str(work)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # Stop compiler children too before releasing the build lock.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise TimeoutError(f"Step5 AllGather build timed out; see {log_path}")
        if returncode or not extension.exists():
            raise RuntimeError(f"Step5 AllGather build failed; see {log_path}")
        module = _load(extension)
        temp = marker.with_suffix(".tmp")
        temp.write_text(json.dumps(info, indent=2))
        temp.replace(marker)
        return module

@functools.lru_cache(maxsize=1)
def load_quant_collective():
    import torch
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Step5 native collective must initialize before graph capture")
    key, info, builder = _build_info()
    root = Path(os.environ.get("HCU_STEP5_NATIVE_CACHE_DIR",
                               f"/tmp/step5-native-cache-{os.getuid()}"))
    return _cached_load(root.expanduser().resolve(), key, info, builder)
