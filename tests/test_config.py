from pathlib import Path

import pytest

from framefind.config import Config, FramefindError


def test_default_data_dir_is_outside_the_repo():
    assert Config.from_env({}).data_dir == Path.home() / ".local/share/framefind"


def test_environment_overrides():
    config = Config.from_env(
        {
            "FRAMEFIND_DATA_DIR": "/a",
            "FRAMEFIND_MODEL": "m",
            "FRAMEFIND_FPS": "2",
            "FRAMEFIND_SERVE_DEVICE": "cuda",
        }
    )
    assert (config.data_dir, config.model_name, config.fps) == (Path("/a"), "m", 2.0)
    assert config.serve_device == "cuda"


def test_explicit_data_dir_beats_environment():
    config = Config.from_env({"FRAMEFIND_DATA_DIR": "/a"}, data_dir=Path("/b"))
    assert config.data_dir == Path("/b")


@pytest.mark.parametrize("fps", ["0", "-1", "nan", "inf", "fast"])
def test_invalid_fps(fps):
    with pytest.raises(FramefindError):
        Config.from_env({"FRAMEFIND_FPS": fps})
