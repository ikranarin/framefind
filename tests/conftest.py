import subprocess
from pathlib import Path

import pytest


def make_video(path: Path, source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source, str(path)]
    subprocess.run(command, check=True)
    return path


@pytest.fixture
def ramp_video(tmp_path: Path) -> Path:
    """5.5 s clip whose brightness rises by 40 (of 255) levels per second."""
    source = "nullsrc=d=5.5:r=10:s=64x64,geq=lum='16+N*4':cb=128:cr=128"
    return make_video(tmp_path / "videos" / "ramp.mp4", source)
