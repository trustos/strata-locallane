"""The picture reader of a Qwen4 GGUF build (setup.qwen4_picture_reader).

The q4_lite engine component holds `strata` and `strata-q4-lite`, no `strata-vision`, so an install found no reader, said "pictures are off for now" and wrote no
`vision` section: the engine then answered every picture with "no image data". The install now compiles the reader from tools/vision when the component has none.

What these tests pin:
  * a component that carries the reader is used as it is, nothing is compiled;
  * a reader compiled earlier from the same sources is used again; one from other sources, or without a record, is compiled again;
  * the compile is our tower without CUDA, into build-vision/, and its record names the sources; nothing is written into the component's folder;
  * where compiling is not allowed (the desktop app, a start) or fails, the answer is None with one plain line, and the install goes on with pictures off;
  * both installs (install_qwen4_gguf, and install_qwen4_metal for the .strata builds on a Mac) ask this function and write the `vision` section with what it returns.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from strata_control import acquisition  # noqa: E402

SRC = "0123456789abcdef"


class Reader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "checkout"
        self.eng = Path(self.tmp.name) / "component"
        self.root.mkdir()
        self.eng.mkdir()
        self.built = self.root / "build-vision" / "bin" / setup.VEXE
        self.stamp = self.root / "build-vision" / "BUILD.json"
        self.said: list[str] = []
        self.calls: list[tuple] = []
        for name, value in (("ROOT", self.root), ("source_hash", lambda parts: SRC), ("find_vcvars", lambda *a, **k: "vcvars64.bat"),
                            ("warn", lambda m, *a, **k: self.said.append("warn: " + str(m))), ("ok", lambda m, *a, **k: self.said.append("ok: " + str(m))),
                            ("say", lambda m="", *a, **k: self.said.append(str(m)))):
            p = mock.patch.object(setup, name, value)
            p.start()
            self.addCleanup(p.stop)

    def compiles(self, *, makes: bool = True, error: BaseException | None = None):
        """cmake_build stands for the compile: it records its call, and makes the program (or not), or stops with `error`."""
        def fake(src, bdir, target, defs, vcvars, bat_name):
            self.calls.append((Path(src), Path(bdir), target, list(defs)))
            if error is not None:
                raise error
            if makes:
                self.built.parent.mkdir(parents=True, exist_ok=True)
                self.built.write_bytes(b"a picture reader")
        p = mock.patch.object(setup, "cmake_build", fake)
        p.start()
        self.addCleanup(p.stop)

    def put_built(self, vision_src: str | None):
        self.built.parent.mkdir(parents=True, exist_ok=True)
        self.built.write_bytes(b"an earlier picture reader")
        if vision_src is not None:
            self.stamp.write_text(json.dumps({"vision": "cpu", "vision_src": vision_src}), encoding="utf-8")

    def test_the_components_own_reader_is_used_and_nothing_is_compiled(self):
        own = self.eng / setup.VEXE
        own.write_bytes(b"the component's reader")
        self.compiles()
        self.assertEqual(setup.qwen4_picture_reader(self.eng), own)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.built.exists())

    def test_a_component_without_a_reader_gets_one_compiled_for_the_cpu(self):
        self.compiles()
        self.assertEqual(setup.qwen4_picture_reader(self.eng), self.built)
        self.assertEqual(len(self.calls), 1)
        src, bdir, target, defs = self.calls[0]
        self.assertEqual((src, bdir, target), (self.root / "tools" / "vision", self.root / "build-vision", "strata-vision"))
        self.assertIn("-DSTRATA_VISION_CUDA=OFF", defs)                       # the Qwen4 mmproj is read on the CPU: no CUDA toolkit is needed for it
        self.assertNotIn("-DSTRATA_VISION_METAL=OFF", defs)                   # a Mac keeps the CMake default (the Metal tower in the same program): a .strata build's `gpu: true` needs it
        self.assertEqual(json.loads(self.stamp.read_text(encoding="utf-8")), {"vision_src": SRC})
        self.assertEqual(sorted(p.name for p in self.eng.iterdir()), [])      # the signed component folder is not written to
        self.assertFalse([s for s in self.said if s.startswith("warn")])

    def test_a_reader_compiled_from_the_same_sources_is_used_again(self):
        self.put_built(SRC)
        self.compiles()
        self.assertEqual(setup.qwen4_picture_reader(self.eng), self.built)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.built.read_bytes(), b"an earlier picture reader")

    def test_a_reader_from_other_sources_or_without_a_record_is_compiled_again(self):
        for record in ("another-source", None):
            with self.subTest(record=record):
                self.calls.clear()
                self.stamp.unlink(missing_ok=True)
                self.put_built(record)
                self.compiles()
                self.assertEqual(setup.qwen4_picture_reader(self.eng), self.built)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.built.read_bytes(), b"a picture reader")
                self.assertEqual(json.loads(self.stamp.read_text(encoding="utf-8"))["vision_src"], SRC)

    def test_a_record_that_cannot_be_read_is_compiled_again(self):
        self.put_built(None)
        self.stamp.write_text("[not a record", encoding="utf-8")
        self.compiles()
        self.assertEqual(setup.qwen4_picture_reader(self.eng), self.built)
        self.assertEqual(len(self.calls), 1)

    def test_where_compiling_is_not_allowed_pictures_are_off_with_one_line(self):
        self.compiles(error=acquisition.AcquisitionRefused("a compile (cmake)"))
        self.assertIsNone(setup.qwen4_picture_reader(self.eng))
        warned = [s for s in self.said if s.startswith("warn")]
        self.assertEqual(len(warned), 1)
        self.assertIn("pictures are off", warned[0])
        self.assertFalse(self.stamp.exists())

    def test_a_compile_that_fails_leaves_pictures_off_and_the_install_goes_on(self):
        for error in (SystemExit(1), OSError("no compiler"), setup.subprocess.CalledProcessError(1, ["cmake"])):
            with self.subTest(error=type(error).__name__):
                self.said.clear()
                self.compiles(error=error)
                self.assertIsNone(setup.qwen4_picture_reader(self.eng))                # returned, never raised
                self.assertEqual(len([s for s in self.said if s.startswith("warn")]), 1)
                self.assertFalse(self.stamp.exists())

    def test_a_compile_that_makes_no_program_is_not_recorded_as_done(self):
        self.compiles(makes=False)
        self.assertIsNone(setup.qwen4_picture_reader(self.eng))
        self.assertFalse(self.stamp.exists())                                          # the next install compiles again

    def test_the_real_no_acquire_switch_stops_the_compile(self):
        """Not a stand-in: cmake_build itself refuses under STRATA_NO_ACQUIRE, before any tool is looked for."""
        with mock.patch.dict(setup.os.environ, {acquisition.ENV: "1"}):
            self.assertIsNone(setup.qwen4_picture_reader(self.eng))
        self.assertFalse(self.built.exists())
        self.assertEqual(len([s for s in self.said if s.startswith("warn")]), 1)


class TheInstallAsksIt(unittest.TestCase):
    """Both installs of Qwen4-35B-A3B had the same check (the reader is not in the package: pictures off); both ask the function now."""

    def setUp(self):
        self.text = (ROOT / "setup.py").read_text(encoding="utf-8")

    def body(self, name: str) -> str:
        start = self.text.index(f"def {name}(")
        return self.text[start:self.text.index("\ndef ", start + 1)]

    def test_install_qwen4_gguf_writes_the_vision_section_with_the_reader_it_got(self):
        gguf = self.body("install_qwen4_gguf")
        self.assertIn("reader = qwen4_picture_reader(Path(eng)) if mmproj is not None else None", gguf)
        self.assertIn('cfg["vision"] = {"exe": str(reader)', gguf)

    def test_install_qwen4_metal_writes_the_vision_section_with_the_reader_it_got(self):
        metal = self.body("install_qwen4_metal")
        self.assertIn("reader = qwen4_picture_reader(Path(eng)) if vision_ok else None", metal)
        self.assertIn('cfg["vision"] = qwen4_family.metal_vision_section(reader, mp,', metal)

    def test_no_install_turns_pictures_off_only_because_the_package_has_no_reader(self):
        self.assertNotIn("is not in the engine package yet", self.text)               # the old line: found missing, pictures off, nothing tried

    def test_the_q4_lite_component_still_carries_no_reader(self):
        """Why the install compiles one. When a package starts to carry strata-vision, the component's own is used (the first test) and this one is changed."""
        from strata_control import shape_engine
        self.assertNotIn("strata-vision", shape_engine.EXTRA_PROGRAMS.get("q4_lite", ()))


if __name__ == "__main__":
    unittest.main()
