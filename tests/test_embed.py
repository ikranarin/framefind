import numpy as np
import pytest
import torch
from transformers import AutoImageProcessor

from framefind.config import Config, FramefindError
from framefind.embed import Embedder, QueryEmbedder, normalize_query

MODEL = Config.model_name


def test_normalize_query():
    assert normalize_query("  A Red\n Car ") == "a red car"
    assert normalize_query("İstanbul") == "istanbul"


@pytest.fixture(scope="module")
def embedder():
    return Embedder(MODEL)


def solid(size, color):
    return np.full((size, size, 3), color, np.uint8)


@pytest.mark.slow
def test_shapes_and_unit_length(embedder):
    images = embedder.embed_images([solid(embedder.image_size, c) for c in (0, 128, 255)])
    text = embedder.embed_text("a dog")
    assert images.shape == (3, text.shape[0])
    assert images.dtype == text.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(images, axis=1), 1, atol=1e-5)
    assert np.linalg.norm(text) == pytest.approx(1, abs=1e-5)


@pytest.mark.slow
def test_query_case_does_not_matter(embedder):
    np.testing.assert_array_equal(embedder.embed_text("A Dog"), embedder.embed_text("a dog"))


@pytest.mark.slow
def test_long_query_is_truncated(embedder):
    assert np.isfinite(embedder.embed_text("a very long query " * 100)).all()


@pytest.mark.slow
def test_matches_the_reference_preprocessing(embedder):
    size = embedder.image_size
    frame = np.random.default_rng(0).integers(0, 256, (size, size, 3), np.uint8)
    pixels = AutoImageProcessor.from_pretrained(MODEL)(images=frame, return_tensors="pt")
    with torch.inference_mode():
        reference = embedder._model.get_image_features(
            pixel_values=pixels["pixel_values"].to(embedder.device, embedder._dtype)
        ).pooler_output[0]
    reference = torch.nn.functional.normalize(reference.float(), dim=0).cpu().numpy()
    assert embedder.embed_images([frame])[0] @ reference > 0.999


@pytest.mark.slow
def test_text_matches_the_right_image(embedder):
    size = embedder.image_size
    images = embedder.embed_images([solid(size, (255, 0, 0)), solid(size, (0, 0, 255))])
    for query, expected in [("red", 0), ("blue", 1), ("kırmızı", 0), ("mavi", 1)]:
        assert np.argmax(images @ embedder.embed_text(query)) == expected


@pytest.mark.slow
def test_text_only_model_gives_the_same_vectors(embedder):
    text_only = QueryEmbedder(MODEL)
    for query in ["a red car", "kalabalık bir sokak"]:
        assert text_only.embed_text(query) @ embedder.embed_text(query) > 0.9999


@pytest.mark.slow
def test_unknown_model():
    with pytest.raises(FramefindError, match="cannot load model"):
        Embedder("framefind/does-not-exist")


@pytest.mark.slow
def test_photos_match_the_full_model(embedder):
    light = QueryEmbedder(MODEL)
    size = light.image_size
    assert size == embedder.image_size
    picture = np.random.default_rng(1).integers(0, 256, (size, size, 3), np.uint8)
    assert light.embed_images([picture])[0] @ embedder.embed_images([picture])[0] > 0.999
