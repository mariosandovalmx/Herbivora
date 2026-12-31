"""The margin/lamina display does not change the analysis command."""

import tempfile
import unittest
from pathlib import Path

from gui.pipeline import build_analyze_args
from gui.state import ProjectState


class AnalysisCommandTests(unittest.TestCase):
    def test_display_classes_do_not_change_the_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProjectState(output_dir=str(Path(tmp)), damage_model="model.pth")
            args = build_analyze_args(state)
        self.assertFalse(any("necrosis" in arg or "marginal" in arg or "lamina" in arg for arg in args))


if __name__ == "__main__":
    unittest.main()
