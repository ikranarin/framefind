import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import make_video

from framefind import index as index_module
from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, LiveIndex, index_folder


class FakeEmbedder:
    """Embeds a frame as its brightness: (brightness, darkness), normalized."""

    image_size = 16

    def embed_images(self, frames):
        light = np.array([f.mean() / 255 for f in frames], np.float32)
        vectors = np.stack([light, 1 - light], axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


DARK = np.array([0, 1], np.float32)


@pytest.fixture
def config(tmp_path):
    return Config(data_dir=tmp_path / "data", batch_size=4)


def unit(*rows):
    return np.array(rows, np.float32)


def add(index, name, vectors):
    index.add_video(name, (1, 1), "hash", [float(i) for i in range(len(vectors))], vectors)


def run(video, config, load=FakeEmbedder):
    return index_folder(video.parent, config, load)


def must_not_load():
    raise AssertionError("the model should not be loaded")


def test_round_trip_and_ranking(config):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/a.mp4", unit([1, 0], [0.6, 0.8]))
        index.save()
    with FrameIndex(config.data_dir) as index:
        hits = index.search(DARK, 10)
    assert [(str(h.path), h.timestamp) for h in hits] == [("/a.mp4", 1.0), ("/a.mp4", 0.0)]
    assert hits[0].score == pytest.approx(0.8)


def test_remove_video(config):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/a.mp4", unit([1, 0]))
        add(index, "/b.mp4", unit([0, 1], [0, 1]))
        index.remove_video(index.videos()[0].id)
        assert len(index) == 2
        assert {str(h.path) for h in index.search(DARK, 10)} == {"/b.mp4"}


def test_unsaved_changes_are_discarded(config):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/a.mp4", unit([1, 0]))
    with FrameIndex(config.data_dir, writable=True) as index:
        assert (index.videos(), len(index)) == ([], 0)


@pytest.mark.parametrize("change", ["add", "remove"])
def test_crash_between_faiss_and_sqlite_is_repaired(config, change):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/a.mp4", unit([1, 0]))
        add(index, "/b.mp4", unit([0, 1]))
        index.save()
        if change == "add":
            add(index, "/c.mp4", unit([0.6, 0.8]))
        else:
            index.remove_video(index.videos()[0].id)

        class Crash(Exception):
            pass

        def crash():
            raise Crash

        real, index._db = index._db, type("Db", (), {"commit": staticmethod(crash)})()
        with pytest.raises(Crash):
            index.save()
        index._db = real
    expected = ["/a.mp4", "/b.mp4"] if change == "add" else ["/b.mp4"]
    with FrameIndex(config.data_dir, writable=True) as index:
        assert [str(v.path) for v in index.videos()] == expected
        assert len(index) == len(expected)
        add(index, "/d.mp4", unit([0.6, 0.8]))  # ids must not collide
        assert len(index.search(DARK, 10)) == len(expected) + 1


def test_search_without_index(config):
    with pytest.raises(FramefindError, match="no index yet"):
        FrameIndex(config.data_dir)


def test_only_one_writer(config):
    with FrameIndex(config.data_dir, writable=True):
        with pytest.raises(FramefindError, match="already running"):
            FrameIndex(config.data_dir, writable=True)


def test_index_folder(ramp_video, config):
    report = run(ramp_video, config)
    assert (report.indexed, report.frames, report.failed) == (1, 6, [])
    with FrameIndex(config.data_dir) as index:
        assert index.search(DARK, 1)[0].timestamp == 0
        assert index.search(DARK, 6)[-1].timestamp == 5


def test_rerun_reads_nothing(ramp_video, config, monkeypatch):
    run(ramp_video, config)
    monkeypatch.setattr(index_module, "hash_file", lambda path: pytest.fail("hashed"))
    assert run(ramp_video, config, must_not_load).unchanged == 1


def test_touched_file_is_hashed_once_but_not_reindexed(ramp_video, config, monkeypatch):
    run(ramp_video, config)
    os.utime(ramp_video, (1, 1))
    assert run(ramp_video, config, must_not_load).unchanged == 1
    monkeypatch.setattr(index_module, "hash_file", lambda path: pytest.fail("hashed"))
    assert run(ramp_video, config, must_not_load).unchanged == 1


def test_changed_video_is_replaced(ramp_video, config):
    run(ramp_video, config)
    make_video(ramp_video, "color=white:d=2:r=10:s=64x64")
    assert run(ramp_video, config).indexed == 1
    with FrameIndex(config.data_dir) as index:
        assert (len(index.videos()), len(index)) == (1, 2)


def test_deleted_video_is_removed_only_below_the_folder(ramp_video, config, tmp_path):
    other = make_video(tmp_path / "other" / "x.mp4", "color=white:d=1:r=10:s=64x64")
    run(ramp_video, config)
    run(other, config)
    ramp_video.unlink()
    assert run(ramp_video, config, must_not_load).removed == 1
    with FrameIndex(config.data_dir) as index:
        assert [v.path for v in index.videos()] == [other]


def test_corrupt_video_does_not_stop_the_run(ramp_video, config):
    (ramp_video.parent / "bad.mp4").write_bytes(b"junk")
    report = run(ramp_video, config)
    assert report.indexed == 1
    assert [path.name for path, _ in report.failed] == ["bad.mp4"]


def test_interrupt_keeps_finished_videos(ramp_video, config):
    make_video(ramp_video.parent / "z.mp4", "color=white:d=1:r=10:s=64x64")

    class Interrupted(FakeEmbedder):
        calls = 0

        def embed_images(self, frames):
            self.calls += 1
            if self.calls > 2:  # the first video takes two batches
                raise KeyboardInterrupt
            return super().embed_images(frames)

    with pytest.raises(KeyboardInterrupt):
        run(ramp_video, config, Interrupted)
    report = run(ramp_video, config)
    assert (report.unchanged, report.indexed) == (1, 1)


@pytest.mark.parametrize("change", [{"model_name": "other"}, {"fps": 2.0}])
def test_settings_mismatch(ramp_video, config, change):
    run(ramp_video, config)
    changed = Config(data_dir=config.data_dir, **change)
    with pytest.raises(FramefindError, match="was built with"):
        run(ramp_video, changed)


def test_failed_first_run_does_not_pin_the_model(ramp_video, config):
    def fail():
        raise FramefindError("cannot load model")

    typo = Config(data_dir=config.data_dir, model_name="typo")
    with pytest.raises(FramefindError, match="cannot load"):
        run(ramp_video, typo, fail)
    assert run(ramp_video, config).indexed == 1


def test_find_video_and_frame_by_hash(ramp_video, config):
    run(ramp_video, config)
    with FrameIndex(config.data_dir) as index:
        sha256 = index.videos()[0].sha256
        assert index.search(DARK, 1)[0].sha256 == sha256
        assert index.find_video(sha256) == ramp_video
        assert index.find_video("other") is None
        assert index.has_frame(sha256, 5.0)
        assert not index.has_frame(sha256, 5.5)
        assert not index.has_frame("other", 5.0)


def test_live_index_opens_once_and_follows_changes(ramp_video, config):
    live = LiveIndex(config)
    with pytest.raises(FramefindError, match="no index yet"), live.open():
        pass
    run(ramp_video, config)
    with live.open() as first:
        assert len(first) == 6
    with live.open() as again:
        assert again is first

    make_video(ramp_video.parent / "z.mp4", "color=white:d=1:r=10:s=64x64")
    run(ramp_video, config)
    with live.open() as updated:
        assert len(updated) == 7
        assert len(updated.search(DARK, 10)) == 7
    live.close()


def test_live_index_notices_a_rebuilt_index(ramp_video, config):
    live = LiveIndex(config)
    run(ramp_video, config)
    with live.open():
        pass
    shutil.rmtree(config.data_dir)
    with pytest.raises(FramefindError, match="no index yet"), live.open():
        pass
    run(ramp_video, Config(data_dir=config.data_dir, model_name="other"))
    with pytest.raises(FramefindError, match="was built with"), live.open():
        pass


def test_live_index_works_from_other_threads(ramp_video, config):
    run(ramp_video, config)
    live = LiveIndex(config)

    def search(_):
        with live.open() as index:
            return len(index.search(DARK, 6))

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(search, range(20))) == [6] * 20


def test_reading_during_the_first_run_does_not_wait_for_it(config):
    """A web search used to fail with "database is locked" until the first save."""
    with FrameIndex(config.data_dir, writable=True) as writer:
        writer.check_setting("model", config.model_name)
        with LiveIndex(config).open() as reader:
            assert len(reader) == 0


def test_a_database_without_tables_counts_as_no_index(config):
    config.data_dir.mkdir()
    (config.data_dir / "index.db").touch()
    with pytest.raises(FramefindError, match="no index yet"):
        FrameIndex(config.data_dir)


def test_find_video_prefers_a_copy_that_exists(config, ramp_video):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/gone.mp4", unit([1, 0]))
        add(index, str(ramp_video), unit([1, 0]))
        assert index.find_video("hash") == ramp_video
        assert index.find_video("other") is None


def test_previews_go_when_their_video_goes(ramp_video, config):
    run(ramp_video, config)
    with FrameIndex(config.data_dir) as index:
        [video] = index.videos()
    preview = config.thumbnail_dir / video.sha256 / "0.0.jpg"
    preview.parent.mkdir(parents=True)
    preview.touch()
    copy = shutil.copy(ramp_video, ramp_video.with_name("copy.mp4"))
    ramp_video.unlink()
    run(ramp_video, config)
    assert preview.exists()  # the copy still uses it
    os.unlink(copy)
    run(ramp_video, config)
    assert not preview.parent.exists()


def test_library_lists_videos_by_name(config):
    with FrameIndex(config.data_dir, writable=True) as index:
        add(index, "/z/Alps.mp4", unit(*[[1, 0]] * 6))
        add(index, "/a/zoo.mp4", unit([1, 0]))
        library = index.library()
    assert [(v.path.name, v.frames, v.length, v.poster) for v in library] == [
        ("Alps.mp4", 6, 6.0, 2.0),
        ("zoo.mp4", 1, 1.0, 0.0),
    ]


def test_progress_reaches_the_end(ramp_video, config):
    seen = []
    index_folder(ramp_video.parent, config, FakeEmbedder, on_progress=seen.append)
    assert seen[0] == "[1/1] ramp.mp4  0%"
    assert seen[-1] == "[1/1] ramp.mp4  91%"  # the last frame is at 5 of 5.5 s
