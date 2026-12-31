"""Sample selection and package boundaries. No installed models required."""
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from gui.calibration import SCALE_MODES
from gui.paths import ensure_demo_images_dir, list_images
from gui.sample_datasets import SAMPLE_DATASETS, stage_samples
from gui.state import ProjectState
from gui.tabs.project_tab import ProjectTab


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "gui" / "sample_datasets.py"


class Samples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "app"
        # A packaged app keeps its originals in the bundle, apart from sample_runs.
        self.bundle = Path(tmp.name).resolve() / "bundle"
        for dataset in SAMPLE_DATASETS:
            folder = self.bundle / dataset.folder
            folder.mkdir(parents=True)
            for name in dataset.photos:
                (folder / name).write_bytes(dataset.mode.encode())
            (folder / "segmentation").mkdir()
            (folder / "segmentation" / "result.jpg").touch()
            (folder / "extra.jpg").touch()
            (folder / "scale_reference.json").touch()
        self.start_patch("gui.paths.app_root", return_value=self.root)
        self.start_patch("gui.paths.bundle_root", return_value=self.bundle)

    def start_patch(self, name, **kwargs):
        patcher = patch(name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_definitions(self):
        expected = [
            ("No scale", "sample_runs/none", "none", 3, "% only"),
            ("Blue circle / scale", "sample_runs/blue", "blue", 7, "% + cm²"),
            ("Mixed batch", "sample_runs/mixed", "mixed", 13,
             "% for all, cm² where calibrated"),
        ]
        self.assertEqual([(s.name, s.folder, s.mode, len(set(s.photos)), s.output)
                          for s in SAMPLE_DATASETS], expected)
        for dataset in SAMPLE_DATASETS:
            self.assertEqual(set(dataset.sources(ROOT)), set(list_images(ROOT / dataset.folder)))

    def tab(self):
        tab = ProjectTab.__new__(ProjectTab)
        tab._state = ProjectState(scale_mode="none")
        tab._job_active = Mock(return_value=False)
        tab._skip_prep_busy = False
        tab._input_refresh_job = None
        tab._skip_segmentation_cb = Mock()
        for name in ("_input_picker", "_output_picker", "_scale_mode", "_scale_diameter",
                     "_skip_segmentation", "_multi_leaf", "_mixed_scale_notice",
                     "_scale_diameter_row", "_on_change", "set_skip_prep_status",
                     "refresh_preview", "refresh_status", "winfo_toplevel"):
            setattr(tab, name, Mock())
        for widget in (tab._input_picker, tab._output_picker, tab._scale_mode):
            widget.get.side_effect = lambda w=widget: w.set.call_args.args[0]
        tab._scale_diameter.get.return_value = "12.75"
        for widget in (tab._skip_segmentation, tab._multi_leaf):
            widget.get.return_value = False
        return tab

    def test_switch(self):
        tab = self.tab()
        state = tab._state
        state.skip_segmentation = True
        for i, dataset in enumerate((*SAMPLE_DATASETS, SAMPLE_DATASETS[0])):
            if i == 1:
                state.multi_leaf_photos = True
            tab._load_sample(dataset)
            folder = self.root / "sample_runs" / dataset.mode
            self.assertEqual(state.input_dir, str(folder))
            self.assertEqual(state.output_dir, str(folder))
            self.assertEqual({p.name for p in list_images(folder)}, set(dataset.photos))
            self.assertEqual(state.batch_scale_mode(), dataset.mode)
            self.assertEqual(tab._scale_mode.get(), SCALE_MODES[dataset.mode])
            self.assertEqual(state.birefnet_known_diameter_mm, 12.75)
            self.assertFalse(state.skip_segmentation or state.multi_leaf_photos)
            result = folder / "result.txt"
            if i < 3:
                self.assertFalse(result.exists())
                result.write_text(dataset.mode)
            else:
                self.assertEqual(result.read_text(), "none")
        tab._mixed_scale_notice.grid.assert_called_once()
        tab._skip_segmentation_cb.assert_called_once_with(run_prep=False)
        tab._multi_leaf.deselect.assert_called_once()
        self.assertEqual(tab.refresh_preview.call_count, 4)
        self.assertEqual(tab.refresh_status.call_count, 4)

    def test_restore_and_preserve_results(self):
        dataset = SAMPLE_DATASETS[0]
        folder = ensure_demo_images_dir(dataset)
        a, b, c = list_images(folder)
        a.unlink()
        b.write_bytes(b"edit")  # same length as "none"
        original_time = c.stat().st_mtime_ns
        result = folder / "analyzed" / "results.csv"
        result.parent.mkdir()
        result.write_bytes(b"existing")
        self.assertEqual(folder, ensure_demo_images_dir(dataset))
        self.assertEqual([f.read_bytes() for f in list_images(folder)], [b"none"] * 3)
        self.assertEqual(c.stat().st_mtime_ns, original_time)
        self.assertEqual(result.read_bytes(), b"existing")

    def test_source_checkout_uses_sample_runs_in_place(self):
        dataset = SAMPLE_DATASETS[0]
        folder = self.root / dataset.folder
        folder.mkdir(parents=True)
        for name in dataset.photos:
            (folder / name).write_bytes(b"original")
        stamps = [(folder / name).stat().st_mtime_ns for name in dataset.photos]
        with patch("gui.paths.bundle_root", return_value=self.root):
            self.assertEqual(ensure_demo_images_dir(dataset), folder)
            self.assertEqual([(folder / name).stat().st_mtime_ns for name in dataset.photos], stamps)
            (folder / dataset.photos[0]).unlink()
            with self.assertRaises(FileNotFoundError):
                ensure_demo_images_dir(dataset)

    @patch("gui.tabs.project_tab.messagebox.showerror")
    def test_missing_is_independent(self, error):
        tab = self.tab()
        a, b, c = SAMPLE_DATASETS
        (self.bundle / b.folder).rename(self.bundle / "missing")
        tab._load_sample(a)
        before = tab._state.input_dir
        tab._load_sample(b)
        self.assertIn(b.name, error.call_args.args[1])
        self.assertEqual(tab._state.input_dir, before)
        tab._load_sample(c)
        self.assertEqual(tab._state.scale_mode, "mixed")
        error.assert_called_once()

    @patch("gui.tabs.project_tab.messagebox.showinfo")
    def test_running_job(self, info):
        tab = self.tab()
        tab._job_active.return_value = True
        tab._load_sample(SAMPLE_DATASETS[0])
        info.assert_called_once()
        self.assertFalse((self.root / "sample_runs").exists())

    def test_packages(self):
        stage = self.root / "payload"
        stage_samples(self.bundle, stage)
        expected = {f"{s.folder}/{name}" for s in SAMPLE_DATASETS for name in s.photos}
        self.assertEqual({p.relative_to(stage).as_posix() for p in stage.rglob("*")
                          if p.is_file()}, expected)

        def manifest(flag):
            return subprocess.check_output([sys.executable, str(SCRIPT), flag], text=True).splitlines()

        self.assertEqual(set(manifest("--list")), expected)
        self.assertEqual(set(manifest("--inno")), {
            f'Source: "..\\sample_runs\\{s.mode}\\{name}"; DestDir: "{{app}}\\sample_runs\\{s.mode}"; '
            'Flags: ignoreversion'
            for s in SAMPLE_DATASETS for name in s.photos
        })
        self.assertEqual(runpy.run_path(str(SCRIPT))["SAMPLE_DATASETS"], SAMPLE_DATASETS)
        for path, rules in {
            "packaging/Herbivora.iss": [r"test_imgs\*", r"test_imgs - *\*", r"sample_runs\*",
                                         r'#include "..\dist\sample_files.iss"'],
            "packaging/build_windows_setup.bat": [r'gui\sample_datasets.py" --inno'],
            "packaging/herbivor.spec": ["sample_datasets.py", "dataset.sources(ROOT)"],
            "packaging/macos_app/launcher.sh": ["! -name 'sample_runs'", "! -name 'test_imgs'"],
            "packaging/build_macos_app_bundle.sh": ["'/test_imgs*'", "'/sample_runs'",
                                                     'gui/sample_datasets.py" "$APP/Contents/Resources/payload/'],
            ".github/workflows/release.yml": [":(exclude)test_imgs*",
                                               ":(exclude)sample_runs", "sample_datasets.py --list",
                                               'HEAD -- "${photos[@]}"'],
            ".gitignore": ["/sample_runs/*/*", "!/sample_runs/*/*.jpg"],
        }.items():
            content = (ROOT / path).read_text(encoding="utf-8")
            for rule in rules:
                self.assertIn(rule, content, path)
