"""CPU tests of native build orchestration; no GPU kernels are executed."""
import importlib.util
import json
import multiprocessing
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "vllm_hcu/model_executor/layers/fused_moe/_step5_native_cache.py"
spec = importlib.util.spec_from_file_location("step5_native_cache_test_target", SOURCE)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def fake_load(path, name, entries):
    if path.read_bytes() != b"valid-extension":
        raise RuntimeError("corrupt extension")
    return name


def concurrent_load(root, builder, queue):
    try:
        with patch.object(cache, "_load", fake_load):
            queue.put(cache._cached_load(Path(root), "key", {"name": "test_native", "arch": "gfx938"}, Path(builder), ("run",), timeout=5))
    except Exception as exc:
        queue.put(repr(exc))


class NativeCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.builder = self.root / "builder.py"
        self.builder.write_text(
            'import pathlib,sys,time\n'
            'work=pathlib.Path(sys.argv[2]);work.mkdir(parents=True,exist_ok=True)\n'
            'with (work/"count").open("a") as f:f.write("built\\n")\n'
            'time.sleep(0.1)\n'
            '(work/"jit").mkdir(exist_ok=True)\n'
            '(work/"jit/test_native.so").write_bytes(b"valid-extension")\n')
        self.info = {"name": "test_native", "arch": "gfx938"}
        self.work = self.root / "test_native/key"

    def load(self, timeout=5):
        with patch.object(cache, "_load", fake_load):
            return cache._cached_load(self.root, "key", self.info, self.builder, ("run",), timeout)

    def test_cold_build_and_warm_hit(self):
        self.assertEqual(self.load(), "test_native")
        self.assertEqual(self.load(), "test_native")
        self.assertEqual((self.work / "count").read_text().splitlines(), ["built"])
        self.assertEqual(json.loads((self.work / "ready.json").read_text())["build"], self.info)

    def test_corrupt_extension_rebuilt_before_load(self):
        self.load()
        (self.work / "jit/test_native.so").write_bytes(b"bad")
        self.load()
        self.assertEqual(len((self.work / "count").read_text().splitlines()), 2)

    def test_bad_marker_rebuilt(self):
        self.load()
        (self.work / "ready.json").write_text("{}"); self.load()
        self.assertEqual(len((self.work / "count").read_text().splitlines()), 2)

    def test_build_failure_not_marked_ready_and_retry_works(self):
        source = self.builder.read_text()
        self.builder.write_text('raise RuntimeError("test build failure")\n')
        with self.assertRaisesRegex(RuntimeError, "build failed; see"):
            self.load()
        self.assertFalse((self.work / "ready.json").exists())
        self.assertIn("test build failure", (self.work / "build.log").read_text())
        self.builder.write_text(source)
        self.load()

    def test_timeout_not_marked_ready(self):
        self.builder.write_text("import time; time.sleep(30)\n")
        with self.assertRaisesRegex(TimeoutError, "build timed out"):
            self.load(timeout=0.1)
        self.assertFalse((self.work / "ready.json").exists())

    def test_processes_share_one_build(self):
        ctx = multiprocessing.get_context("fork")
        queue = ctx.Queue()
        workers = [ctx.Process(target=concurrent_load, args=(str(self.root), str(self.builder), queue)) for _ in range(4)]
        for worker in workers: worker.start()
        try:
            for worker in workers:
                worker.join(10)
                self.assertEqual(worker.exitcode, 0)
            self.assertEqual([queue.get(timeout=2) for _ in workers], ["test_native"] * 4)
            self.assertEqual(len((self.work / "count").read_text().splitlines()), 1)
        finally:
            for worker in workers:
                if worker.is_alive(): worker.kill(); worker.join()
            queue.close()

    def test_source_runtime_and_arch_change_cache_key(self):
        build = self.root / "sources"; build.mkdir()
        builder = build / cache._MODULES["owner_add_norm"][1]
        builder.write_text("first")
        (build / "step5_owner_add_norm_kernel.cu").write_text("kernel")
        def key(arch="gfx938"):
            cache._build_info.cache_clear()
            return cache._build_info("owner_add_norm", arch)[0]
        with patch.object(cache, "_BUILD_DIR", build), patch.object(cache, "_KERNEL_SOURCE", build / "step5_owner_add_norm_kernel.cu"), patch.object(cache, "_runtime_info", return_value={"abi": "first"}) as runtime:
            first = key()
            builder.write_text("second"); second = key()
            self.assertNotEqual(first, second)
            self.assertNotEqual(second, key("gfx942"))
            runtime.return_value = {"abi": "second"}
            self.assertNotEqual(second, key())
        cache._build_info.cache_clear()

    def test_packaged_build_sources_are_complete(self):
        import ast
        import fnmatch
        root = SOURCE.parents[4]
        setup = ast.parse((root / "setup.py").read_text())
        package_data = None
        for node in ast.walk(setup):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
                for kw in node.keywords:
                    if kw.arg == "package_data": package_data = ast.literal_eval(kw.value)
        package = "vllm_hcu"
        self.assertTrue(any(fnmatch.fnmatch("csrc/step5_owner_add_norm_kernel.cu", pattern)
                            for pattern in package_data[package]))
        self.assertTrue((cache._BUILD_DIR / "__init__.py").is_file())
        self.assertEqual(cache._KERNEL_SOURCE, root / "vllm_hcu/csrc/step5_owner_add_norm_kernel.cu")
        self.assertTrue(cache._KERNEL_SOURCE.is_file())
        for _, builder, _ in cache._MODULES.values():
            self.assertTrue((cache._BUILD_DIR / builder).is_file())
            ast.parse((cache._BUILD_DIR / builder).read_text())

    def test_capture_never_builds_or_loads(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: True))
        with patch.dict("sys.modules", {"torch": torch}), patch.object(cache, "_initialize") as initialize:
            with self.assertRaisesRegex(RuntimeError, "before graph capture"):
                cache.load_step5_native("owner_add_norm")
            initialize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
