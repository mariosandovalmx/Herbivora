"""Sample photos under sample_runs, shared by Project and the release builders.

Results are written beside the photos. Keep the top-level photos unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple


class SampleDataset(NamedTuple):
    name: str
    folder: str
    mode: str
    output: str
    photos: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.name}  ·  {len(self.photos)} photos  ·  {self.output}"

    def sources(self, root: Path) -> list[Path]:
        paths = [root / self.folder / name for name in self.photos]
        for path in paths:
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(f"Missing original sample photo: {path}")
        return paths


_NO_SCALE = ("Leaf_Hole (1).jpg", "Leaf_Hole (194).jpg", "Leaf_Hole (367).jpg")
_BLUE = (
    "PXL_20260525_234036988.jpg",
    "PXL_20260525_234116142.jpg",
    "PXL_20260525_234924825.jpg",
    "PXL_20260525_235044007.jpg",
    "PXL_20260525_235435985.jpg",
    "PXL_20260525_235442773.jpg",
    "PXL_20260810_235721011.jpg",
)
_MIXED = _NO_SCALE + _BLUE + (
    "PXL_20261209_044825577.jpg",
    "PXL_20261209_045732057.jpg",
    "PXL_20261209_045747156.jpg",
)

SAMPLE_DATASETS = (
    SampleDataset("No scale", "sample_runs/none", "none", "% only", _NO_SCALE),
    SampleDataset("Blue circle / scale", "sample_runs/blue", "blue", "% + cm²", _BLUE),
    SampleDataset("Mixed batch", "sample_runs/mixed", "mixed",
                  "% for all, cm² where calibrated", _MIXED),
)


def stage_samples(root: Path, destination: Path) -> None:
    """Populate a fresh package payload from the same allowlist as Project."""
    import shutil

    for dataset in SAMPLE_DATASETS:
        sources = dataset.sources(root)
        folder = destination / dataset.folder
        folder.mkdir(parents=True, exist_ok=False)
        for source in sources:
            shutil.copyfile(source, folder / source.name)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent
    if sys.argv[1] == "--inno":
        # Resolve sources relative to the Inno script in packaging/.
        for dataset in SAMPLE_DATASETS:
            for photo in dataset.sources(root):
                folder = dataset.folder.replace("/", "\\")
                print(f'Source: "..\\{folder}\\{photo.name}"'
                      f'; DestDir: "{{app}}\\{folder}"; Flags: ignoreversion')
    elif sys.argv[1] == "--list":
        for dataset in SAMPLE_DATASETS:
            for photo in dataset.photos:
                print(f"{dataset.folder}/{photo}")
    else:
        stage_samples(root, Path(sys.argv[1]))
