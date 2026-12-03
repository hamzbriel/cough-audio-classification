import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "Windows batch launcher")
class WindowsLauncherTests(unittest.TestCase):
    def test_run_uses_python_on_path_without_venv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = Path(__file__).resolve().parents[1] / "run_windows.bat"
            (root / "run_windows.bat").write_bytes(source.read_bytes())
            (root / "streamlit.py").write_text(
                'import sys\nif __name__ == "__main__": print("STREAMLIT_CALLED", *sys.argv[1:])\n'
            )
            env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            result = subprocess.run(
                ["cmd", "/d", "/c", str(root / "run_windows.bat")],
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                env=env, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("STREAMLIT_CALLED run app.py", result.stdout)
