import subprocess

import numpy as np
import pytest
from conftest import make_video

from framefind.config import FramefindError
from framefind.ingest import VideoError, find_videos, probe_duration, sample_frames


def test_find_videos_recurses_and_filters(tmp_path):
    for name in ["b.mp4", "sub/A.MKV", "notes.txt"]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    (tmp_path / "folder.mp4").mkdir()
    assert find_videos(tmp_path) == [tmp_path / "b.mp4", tmp_path / "sub/A.MKV"]


def test_find_videos_needs_a_folder(tmp_path):
    with pytest.raises(FramefindError):
        find_videos(tmp_path / "missing")


def test_probe_duration(ramp_video):
    assert probe_duration(ramp_video) == pytest.approx(5.5, abs=0.1)


@pytest.mark.parametrize("fps,count", [(1, 6), (2, 11), (0.5, 3)])
def test_frames_match_their_timestamps(ramp_video, fps, count):
    frames = list(sample_frames(ramp_video, fps, 32))
    assert [t for t, _ in frames] == [i / fps for i in range(count)]
    for timestamp, frame in frames:
        assert frame.shape == (32, 32, 3)
        # 40 luma levels per second, expanded from video range (16-235) to 0-255.
        expected = min(timestamp * 40 * 255 / 219, 255)
        assert np.mean(frame) == pytest.approx(expected, abs=4)


def test_no_timestamp_past_the_end(tmp_path):
    video = make_video(tmp_path / "v.mp4", "testsrc=d=3:r=30:s=64x64")
    assert [t for t, _ in sample_frames(video, 1, 16)] == [0, 1, 2]


def test_very_short_video_has_one_frame(tmp_path):
    video = make_video(tmp_path / "v.mp4", "testsrc=d=0.2:r=10:s=64x64")
    assert [t for t, _ in sample_frames(video, 1, 16)] == [0]


def test_unusual_filename(tmp_path):
    video = make_video(tmp_path / "it's 100% a:b, ğ.mp4", "testsrc=d=1:r=10:s=64x64")
    assert len(list(sample_frames(video, 1, 16))) == 1


def test_corrupt_file(tmp_path):
    video = tmp_path / "bad.mp4"
    video.write_bytes(b"not a video")
    with pytest.raises(VideoError):
        list(sample_frames(video, 1, 16))


def test_audio_only_file(tmp_path):
    video = tmp_path / "sound.mp4"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(video)]
    subprocess.run(command, check=True)
    with pytest.raises(VideoError, match="no video stream"):
        list(sample_frames(video, 1, 16))


def test_stopping_early_is_clean(ramp_video):
    frames = sample_frames(ramp_video, 1, 16)
    next(frames)
    frames.close()
