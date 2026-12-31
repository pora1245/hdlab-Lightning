"""Host-side regression tests for the exported model-card interface."""
import contextlib
import io
import json
import re
from pathlib import Path, PureWindowsPath
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build
import components


class ModelCards(unittest.TestCase):
    def export(self, profile, **options):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        name, selected, switches = build.resolve(profile, **options)
        with contextlib.redirect_stdout(io.StringIO()):
            components.export(root, name, selected, switches, build.FEATURES)
            build.check_manifest(root)
        paths = json.loads((root / "sources.json").read_text())
        self.assertTrue(all(PureWindowsPath(p).as_posix() == p for p in paths))
        self.assertFalse(any(p.startswith("cuda/dma/") for p in paths))
        return root, paths

    def test_public(self):
        for q in ("fitq10", "fitq20"):
            for vision in (False, True):
                for drafter in ("off", "dynamic"):
                    with self.subTest(quant=q, vision=vision, drafter=drafter):
                        root, paths = self.export("public/muse_glimmer15", quant=q, vision=vision, drafter=drafter)
                        self.assertIn(f"cuda/quant/{q}/{q}_kernels.cu", paths)
                        self.assertFalse(any(p.startswith((
                            "cuda/comm/", "cuda/capabilities/", "cuda/quant/fractional_q4/",
                            "cuda/quant/fp8/", "cuda/epilogue/",
                        )) for p in paths))
                        self.assertNotIn("cuda/core/router_topk.cuh", paths)
                        if q == "fitq20":
                            for moe_f in (
                                "cuda/quant/fitq20/fitq20_smem_reuse.cu",
                                "cuda/quant/fitq20/fitq20_moe.cuh",
                                "cuda/quant/fitq20/fitq20_grouped.cuh",
                                "cuda/quant/fitq20/fitq20_expert_prefill.cuh",
                                "cuda/quant/fitq20/fitq_split.cuh",
                            ):
                                self.assertNotIn(moe_f, paths)
                        cfgs = [p for p in paths if p.startswith("configs/") and p.endswith(".toml")]
                        self.assertTrue(cfgs, "expected at least one config")
                        for cfg in cfgs:
                            self.assertEqual(
                                build.tomllib.loads((root / cfg).read_text()).get("quant"),
                                q,
                                f"config quant mismatch in {cfg}",
                            )
                        self.assertEqual("cuda/models/muse_glimmer15/glimmer15_vision.cuh" in paths, vision)
                        self.assertEqual("cuda/models/muse_glimmer15/glimmer15_dflash2.cuh" in paths, drafter == "dynamic")
                        win32 = (root / "crates/hdlab-worker/src/win32.rs").read_text()
                        for sym in ("struct MappedRegion", "OpenFileMappingW", "FILE_MAP_READ"):
                            self.assertEqual(sym in win32, vision, f"win32.rs {sym} mismatch for vision={vision}")
                        if not vision:
                            for rs in (root / "crates/hdlab-worker/src").glob("*.rs"):
                                self.assertNotIn("MappedRegion", rs.read_text(), f"leaked MappedRegion in {rs.name}")
                            self.assertFalse(any(p.endswith("_vision.toml") for p in paths))
                        launch = (root / "crates/hdlab-core/src/launch.rs").read_text()
                        if drafter == "dynamic":
                            self.assertIn('if p.dspark() { "block-tap" } else { p.draft.as_str() }', launch)
                            self.assertIn("fn glimmer_dflash2_manifest_maps_to_block_tap()", launch)
                        compile((root / "tools/build.py").read_bytes(), "build.py", "exec")

    def test_bindings(self):
        for tier in ("public", "dev"):
            with self.assertRaises(ValueError) as error:
                build.resolve(tier + "/muse_glimmer15", drafter="fused")
            self.assertEqual("Stage 2" in str(error.exception), tier == "dev")

    def test_dependency_owners(self):
        for model in ("gemma4", "deepseek_v41_fitq20", "qwen38_fn"):
            with self.subTest(model=model):
                root, paths = self.export("dev/" + model)
                if model == "gemma4":
                    rules = build.tomllib.loads((root / "features.toml").read_text())
                    deny = re.compile(rules["build"]["excluded"], re.I)
                    for term in ("hdlab_comm", "hdlab_dma", "bounce_dma", "BounceDma", "hdlab::comm::"):
                        self.assertRegex(term, deny)
                        self.assertFalse(any(term in (root / path).read_text() for path in paths))
                self.assertEqual("cuda/comm/collective.cpp" in paths, model != "gemma4")
                if model == "deepseek_v41_fitq20":
                    self.assertIn("cuda/quant/fitq20/fitq20_smem_reuse.cu", paths)
                    self.assertIn("cuda/quant/fitq20/fitq20_moe.cuh", paths)
                    cm = (root / "cuda/quant/fitq20/CMakeLists.txt").read_text()
                    self.assertIn("HDLAB_ENABLE_FITQ20_MOE", cm)
                    self.assertIn("HDLAB_ENABLE_MODEL_DEEPSEEK_V41", cm)
                self.assertEqual("cuda/capabilities/vision/vision_encoder.cpp" in paths, model == "qwen38_fn")
                self.assertEqual("cuda/capabilities/drafter/drafter_suite.cpp" in paths, model == "qwen38_fn")
        _, selected, switches = build.resolve("dev/deepseek_v41_fitq20", quant="mxfp", drafter="dynamic")
        self.assertNotIn("quant_fitq20", selected)
        self.assertEqual(switches, {"HDLAB_DSV41_QUANT_MXFP", "HDLAB_DSV41_DRAFTER"})

    def test_qwen_text_only_has_no_missing_vision_fixture(self):
        root, paths = self.export("dev/qwen38_fn", vision=False)
        self.assertFalse(any(p.endswith("_vision.toml") for p in paths))
        for src in (root / "crates").rglob("*.rs"):
            self.assertNotIn("_vision.toml", src.read_text())

    def test_windows_build_layout_and_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dll = root / "build/card/cuda/hdlab_backend.dll"
            exe = root / "build/card/rust/release/hdlab-worker.exe"
            dll.parent.mkdir(parents=True)
            exe.parent.mkdir(parents=True)
            dll.write_bytes(b"MZfixture")
            exe.write_bytes(b"MZhdlab_backend.dll")
            with (patch.object(build, "ROOT", root), patch.object(build, "run") as run,
                  patch.object(build.os, "name", "nt"),
                  patch.object(build, "output", return_value=" Function fixture: REG:1 STACK:0")):
                folder = build.build("card", set(), set(), 4, root, "120-real", True)
                args = run.call_args_list[0].args[0]
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120-real", args)
                self.assertIn("-DHDLAB_FAST_FMAD=ON", args)
                self.assertEqual([p.name for p in build.binaries(folder)],
                                 ["hdlab_backend.dll", "hdlab-serve.exe", "hdlab-worker.exe"])
                self.assertEqual((exe.parent / dll.name).read_bytes(), dll.read_bytes())
                build.inspect_binary(dll, components.PUBLIC_DENY)
                build.inspect_binary(exe, components.PUBLIC_DENY)
                exe.write_bytes(exe.read_bytes() + "cuBLASLt".encode("utf-16le"))
                with self.assertRaisesRegex(ValueError, "cuBLAS"):
                    build.inspect_binary(exe, components.PUBLIC_DENY)


if __name__ == "__main__":
    unittest.main()
