"""Smoke tests: import of modified modules (no GUI run), Sistema tab helpers,
Ollama dropdown functions (list_ollama_models, _strip_model_label) mocked.
gradio is not installed in this workspace: a minimal stub is injected so the
module imports and the app-builder can be exercised."""
from __future__ import annotations
import sys, types, unittest
from unittest import mock
import urllib.error

sys.path.insert(0, ".")
sys.path.append("/workspace/.local/lib/python3.11/site-packages")

from muphrid import hardware, config


def _install_missing_optional_modules():
    """Stub optional deps absent in this test environment (not used in tests)."""
    for modname in ("astropy", "numpy"):
        try:
            __import__(modname)
        except Exception:
            sys.modules[modname] = types.ModuleType(modname)


def _install_gradio_stub():
    if "gradio" in sys.modules:
        return
    gr = types.ModuleType("gradio")
    class _Dummy:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return self
        def __getattr__(self, name): return _Dummy()
        def click(self, *a, **k): return None
        def change(self, *a, **k): return None
        def then(self, *a, **k): return self
        def submit(self, *a, **k): return self
        def input(self, *a, **k): return self
        def select(self, *a, **k): return self
        def blur(self, *a, **k): return self
        def upload(self, *a, **k): return self
        def clear(self, *a, **k): return self
    class _Ctx(_Dummy):
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def then(self, *a, **k): return self
        def click(self, *a, **k): return _Ctx()
        def change(self, *a, **k): return _Ctx()
        def submit(self, *a, **k): return _Ctx()
        def input(self, *a, **k): return _Ctx()
        def select(self, *a, **k): return _Ctx()
        def blur(self, *a, **k): return _Ctx()
        def upload(self, *a, **k): return _Ctx()
        def clear(self, *a, **k): return _Ctx()
    class Blocks(_Ctx):
        pass
    gr.Blocks = Blocks
    gr.render = lambda *a, **k: (lambda f: f)
    gr.on = lambda *a, **k: None
    for name in ("Tab", "Row", "Column", "Markdown", "Dropdown", "Checkbox",
                 "Number", "Button", "Textbox", "Gallery", "Image", "File",
                 "Slider", "Radio", "Chatbot", "JSON", "HTML", "DataFrame",
                 "Accordion", "Group", "State", "UploadButton", "ImageEditor",
                 "Video", "Audio", "Model3D", "Code", "ColorPicker", "Label",
                 "Highlight", "AnnotatedImage", "Dataset", "Timer"):
        setattr(gr, name, _Ctx)
    gr.update = lambda *a, **k: None
    sys.modules["gradio"] = gr


class ImportTests(unittest.TestCase):
    def test_import_config(self):
        from muphrid import config as c
        self.assertTrue(hasattr(c, "list_ollama_models"))
        self.assertTrue(hasattr(c, "OllamaUnavailable"))
        self.assertTrue(hasattr(c, "_get_model_defaults"))
    def test_import_doctor(self):
        from muphrid import doctor as d
        self.assertTrue(hasattr(d, "detect_all"))
    def test_import_tools(self):
        from muphrid.tools.linear import noise_reduction, gradient
        from muphrid.tools.nonlinear import star_removal
        from muphrid.hardware import graxpert_gpu_enabled, starnet_acceleration
        self.assertTrue(callable(graxpert_gpu_enabled))


class OllamaLogicTests(unittest.TestCase):
    def test_list_ollama_models_unavailable(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(config.OllamaUnavailable):
                config.list_ollama_models()
    def test_list_ollama_models_mock(self):
        resp = types.SimpleNamespace(read=lambda: b'{"models": [{"name": "gemma4:e4b", "size": 4000000000, "modified_at": "2026-01-01T00:00:00Z"}]}')
        cm = mock.MagicMock(); cm.__enter__.return_value = resp; cm.__exit__.return_value = None
        with mock.patch("urllib.request.urlopen", return_value=cm):
            models = config.list_ollama_models()
        self.assertEqual(models[0]["name"], "gemma4:e4b")
        self.assertAlmostEqual(models[0]["size_gb"], 4.0)
    def test_get_model_defaults_ollama_dynamic(self):
        d = config._get_model_defaults("gemma4:e4b", "ollama")
        self.assertEqual(d["provider"], "ollama")
    def test_get_model_defaults_known(self):
        d = config._get_model_defaults("qwen2.5:14b", "ollama")
        self.assertEqual(d["temperature"], 0.0)


class GradioAppTests(unittest.TestCase):
    """gradio_app import + Sistema tab helpers + _strip_model_label."""
    def test_strip_model_label(self):
        _install_gradio_stub()
        from muphrid.gradio_app import _strip_model_label
        self.assertEqual(_strip_model_label("gemma4:e4b — 5.6 GB"), "gemma4:e4b")
        self.assertEqual(_strip_model_label("gemma4:e4b (5.6 GB)"), "gemma4:e4b")
        self.assertEqual(_strip_model_label("gemma4:e4b"), "gemma4:e4b")
    def test_system_report_md(self):
        _install_gradio_stub()
        from muphrid.gradio_app import _system_report_md
        text = _system_report_md()
        self.assertIn("Hardware rilevato", text)
        self.assertIn("CPU", text)
        self.assertIn("Impostazioni effettive", text)
    def test_sistema_tab_wiring(self):
        _install_gradio_stub()
        import inspect
        from muphrid import gradio_app
        src = inspect.getsource(gradio_app)
        self.assertIn('gr.Tab("Sistema")', src)
        self.assertIn("Aggiorna stato sistema", src)
        self.assertIn("Aggiorna modelli", src)


class SistemaTabSmokeTests(unittest.TestCase):
    """Build the Blocks app with Ollama mocked (Ollama not running here)."""
    def test_build_app(self):
        _install_gradio_stub()
        import muphrid.gradio_app as ga
        fn = getattr(ga, "build_app", None) or getattr(ga, "create_app", None) or getattr(ga, "main", None)
        self.assertIsNotNone(fn, "no app builder found in gradio_app")
        fake_models = [{"name": "gemma4:e4b", "size": 5600000000, "size_gb": 5.6, "modified": "2026-01-01"}]
        with mock.patch.object(config, "list_ollama_models", return_value=fake_models), \
             mock.patch.object(config, "check_dependencies", lambda *a, **k: None):
            fn()


if __name__ == "__main__":
    unittest.main(verbosity=2)
