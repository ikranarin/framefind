import numpy as np
import pytest
from conftest import make_video
from fastapi.testclient import TestClient

from framefind import api
from framefind.config import Config
from framefind.index import index_folder


class FakeEmbedder:
    """Embeds frames as (brightness, darkness) and every query as "dark"."""

    image_size = 16

    def embed_images(self, frames):
        light = np.array([f.mean() / 255 for f in frames], np.float32)
        vectors = np.stack([light, 1 - light], axis=1)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_text(self, text):
        return np.array([0, 1], np.float32)


@pytest.fixture
def config(tmp_path):
    return Config(data_dir=tmp_path / "data")


@pytest.fixture
def client(ramp_video, config):
    index_folder(ramp_video.parent, config, FakeEmbedder)
    with TestClient(api.create_app(config, FakeEmbedder), base_url="http://127.0.0.1") as client:
        yield client


def first_result(client):
    return client.get("/api/search", params={"q": "dark"}).json()["results"][0]


def test_search(client, ramp_video):
    response = client.get("/api/search", params={"q": "dark", "k": 1})
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert (result["name"], result["timestamp"], result["clock"]) == ("ramp.mp4", 0, "00:00:00")
    assert result["play_command"] == f"ffplay -ss 0 {ramp_video}"
    assert response.json()["ms"] >= 0


def test_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "framefind" in response.text


@pytest.mark.parametrize("params,status", [({"q": " "}, 400), ({}, 422), ({"q": "x", "k": 0}, 422)])
def test_bad_searches(client, params, status):
    assert client.get("/api/search", params=params).status_code == status


def test_model_is_loaded_once_at_startup(ramp_video, config):
    index_folder(ramp_video.parent, config, FakeEmbedder)
    loads = []

    def load():
        loads.append(1)
        return FakeEmbedder()

    app = api.create_app(config, load)
    assert loads == []
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert loads == [1]
        first_result(client)
        first_result(client)
    assert loads == [1]


def test_server_runs_without_an_index_and_picks_it_up(ramp_video, config):
    with TestClient(api.create_app(config, FakeEmbedder), base_url="http://127.0.0.1") as client:
        response = client.get("/api/search", params={"q": "x"})
        assert response.status_code == 503
        assert "no index yet" in response.json()["detail"]
        index_folder(ramp_video.parent, config, FakeEmbedder)
        assert first_result(client)["name"] == "ramp.mp4"


def test_new_videos_appear_without_a_restart(client, ramp_video, config):
    make_video(ramp_video.parent / "new.mp4", "color=white:d=1:r=10:s=64x64")
    index_folder(ramp_video.parent, config, FakeEmbedder)
    results = client.get("/api/search", params={"q": "x"}).json()["results"]
    assert {result["name"] for result in results} == {"ramp.mp4", "new.mp4"}


def test_thumbnail_is_made_once(client, monkeypatch):
    url = first_result(client)["thumb_url"]
    response = client.get(url)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content.startswith(b"\xff\xd8")
    monkeypatch.setattr(api, "save_frame", lambda *args: pytest.fail("made again"))
    assert client.get(url).content == response.content


def test_thumbnail_only_for_indexed_frames(client):
    video = first_result(client)["thumb_url"].rsplit("/", 1)[0]
    assert client.get(f"{video}/0.5.jpg").status_code == 404
    assert client.get(f"{video}/5.0.jpg").status_code == 200


def test_video_supports_seeking(client, ramp_video):
    url = first_result(client)["video_url"]
    data = ramp_video.read_bytes()
    whole = client.get(url)
    assert (whole.status_code, whole.content) == (200, data)
    assert whole.headers["content-type"] == "video/mp4"
    assert whole.headers["accept-ranges"] == "bytes"
    part = client.get(url, headers={"Range": "bytes=100-199"})
    assert (part.status_code, part.content) == (206, data[100:200])
    assert part.headers["content-range"] == f"bytes 100-199/{len(data)}"


@pytest.mark.parametrize(
    "path",
    [
        "/api/video/unknown",
        "/api/video/..%2F..%2Fetc%2Fpasswd",
        "/api/video/%2Fetc%2Fpasswd",
        "/api/thumb/unknown/0.0.jpg",
        "/api/thumb/..%2F..%2Fx/0.0.jpg",
    ],
)
def test_only_indexed_videos_are_served(client, path):
    assert client.get(path).status_code == 404


def test_deleted_video_is_not_found(client, ramp_video):
    result = first_result(client)
    ramp_video.unlink()
    assert client.get(result["video_url"]).status_code == 404
    assert client.get(result["thumb_url"]).status_code == 404


def test_other_host_names_are_rejected(client):
    assert client.get("/api/search?q=x", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/search?q=x", headers={"Host": "localhost:8000"}).status_code == 200
