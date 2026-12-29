import numpy as np
import pytest
from conftest import make_video
from PIL import Image

from framefind import cli
from framefind.cli import build_parser, main, open_socket


def test_parses_search():
    args = build_parser().parse_args(["search", "a red car", "-k", "3"])
    assert (args.query, args.top_k) == ("a red car", 3)


@pytest.mark.parametrize("argv", [[], ["index"], ["search", "x", "-k", "0"], ["serve", "-p", "x"]])
def test_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


class FakeEmbedder:
    image_size = 16

    def embed_images(self, frames):
        return np.tile(np.array([[1, 0]], np.float32), (len(frames), 1))

    def embed_text(self, text):
        return np.array([1, 0], np.float32)


def test_index_then_search(ramp_video, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_embedder", lambda config: FakeEmbedder())
    data = ["--data-dir", str(tmp_path / "data")]
    assert main([*data, "index", str(ramp_video.parent)]) == 0
    assert "1 indexed (6 frames)" in capsys.readouterr().out
    assert main([*data, "search", "anything"]) == 0
    output = capsys.readouterr().out
    assert "1.00  ramp.mp4 @ 00:00:0" in output
    assert f"ffplay -ss {output.split('-ss ')[1][0]} {ramp_video}" in output


def test_list_and_search_by_picture(ramp_video, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_embedder", lambda config: FakeEmbedder())
    data = ["--data-dir", str(tmp_path / "data")]
    main([*data, "index", str(ramp_video.parent)])
    capsys.readouterr()
    assert main([*data, "list"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"00:00:06  {ramp_video}",
        "1 videos, 00:00:06 in total, 6 frames",
    ]
    picture = tmp_path / "photo.png"
    Image.new("RGB", (40, 30), "white").save(picture)
    assert main([*data, "search", "--image", str(picture)]) == 0
    assert "1.00  ramp.mp4" in capsys.readouterr().out
    assert main([*data, "search", "--image", str(ramp_video)]) == 1
    assert "cannot read this picture" in capsys.readouterr().err
    assert main([*data, "search", "--image", "/missing.png"]) == 1
    assert "cannot open /missing.png" in capsys.readouterr().err


def test_failed_video_sets_the_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_embedder", lambda config: FakeEmbedder())
    (tmp_path / "bad.mp4").write_bytes(b"junk")
    assert main(["--data-dir", str(tmp_path / "data"), "index", str(tmp_path)]) == 1
    assert "1 failed" in capsys.readouterr().out


@pytest.mark.parametrize("query,message", [("cat", "no index yet"), (" ", "empty")])
def test_search_errors_are_readable(tmp_path, capsys, query, message):
    assert main(["--data-dir", str(tmp_path / "none"), "search", query]) == 1
    assert message in capsys.readouterr().err


def test_server_listens_on_this_computer_only():
    with open_socket(0) as listener:
        assert listener.getsockname()[0] == "127.0.0.1"


def test_port_in_use_fails_before_loading_the_model(tmp_path, capsys):
    with open_socket(0) as listener:
        port = str(listener.getsockname()[1])
        assert main(["--data-dir", str(tmp_path), "serve", "--port", port]) == 1
    assert f"cannot use port {port}" in capsys.readouterr().err


@pytest.mark.slow
def test_real_model_end_to_end(tmp_path, capsys):
    for color in ["red", "blue"]:
        make_video(tmp_path / f"{color}.mp4", f"color={color}:d=3:r=10:s=64x64")
    data = ["--data-dir", str(tmp_path / "data")]
    assert main([*data, "index", str(tmp_path)]) == 0
    capsys.readouterr()
    for query, expected in [("blue", "blue.mp4"), ("kırmızı", "red.mp4")]:
        main([*data, "search", query, "-k", "1"])
        assert expected in capsys.readouterr().out
