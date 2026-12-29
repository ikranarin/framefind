"""Turn frames and text queries into comparable unit vectors with SigLIP 2."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, SiglipTextModel, SiglipVisionModel
from transformers.utils import logging as transformers_logging

from framefind.config import FramefindError

TEXT_LENGTH = 64
"""SigLIP 2 was trained on text padded to exactly this many tokens."""


def normalize_query(text: str) -> str:
    """Lowercase text the way SigLIP 2's training data was.

    Turkish dotted capital I is mapped to a plain "i" first, because Python would
    otherwise lowercase it to "i" plus a stray combining dot.
    """
    return " ".join(text.replace("İ", "i").lower().split())


def _load_cached_first(loader: Any, name: str, **options: Any) -> Any:
    """Load from the local cache, contacting Hugging Face only on first use."""
    # Progress bars are only worth showing for a download.
    transformers_logging.disable_progress_bar()
    try:
        return loader.from_pretrained(name, local_files_only=True, **options)
    except OSError:
        pass
    finally:
        transformers_logging.enable_progress_bar()
    try:
        return loader.from_pretrained(name, **options)
    except (OSError, ValueError) as error:
        raise FramefindError(f"cannot load model '{name}': {error}") from error


def _dtype_for(device: str) -> torch.dtype:
    return torch.float16 if device.startswith("cuda") else torch.float32


def _pixels(frames: Sequence[np.ndarray], device: str, dtype: torch.dtype) -> torch.Tensor:
    # Same as the model's own preprocessing: scale 0..255 to -1..1.
    pixels = torch.from_numpy(np.stack(frames)).to(device)
    return pixels.permute(0, 3, 1, 2).to(dtype) / 127.5 - 1


def _tokenize(tokenizer: Any, text: str) -> torch.Tensor:
    # Only the ids, no attention mask: SigLIP was trained attending to the padding too.
    return tokenizer(
        [normalize_query(text)],
        padding="max_length",
        max_length=TEXT_LENGTH,
        truncation=True,
        return_tensors="pt",
    )["input_ids"]


def _unit(vectors: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


class QueryEmbedder:
    """For searching an index that already exists: the text half of the model.

    Gives the same query vectors as ``Embedder`` with much less memory. The image half
    is loaded when the first photo is searched for, and then kept.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        """Load the text model, downloading it on first use."""
        transformers_logging.set_verbosity_error()
        self.device = device
        self._name = model_name
        self._tokenizer = _load_cached_first(AutoTokenizer, model_name)
        self._model = self._load(SiglipTextModel)
        self._vision_model: Any = None
        self._vision_lock = threading.Lock()

    def _load(self, model_class: Any) -> Any:
        model = _load_cached_first(model_class, self._name, dtype=_dtype_for(self.device))
        return model.to(self.device).eval()

    @property
    def _vision(self) -> Any:
        with self._vision_lock:
            if self._vision_model is None:
                self._vision_model = self._load(SiglipVisionModel)
            return self._vision_model

    @property
    def image_size(self) -> int:
        """Side length of the square images the model takes."""
        return self._vision.config.image_size

    @torch.inference_mode()
    def embed_images(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Embed RGB uint8 images of ``image_size`` squared; returns float32 unit rows."""
        pixels = _pixels(frames, self.device, _dtype_for(self.device))
        return _unit(self._vision(pixel_values=pixels).pooler_output)

    @torch.inference_mode()
    def embed_text(self, text: str) -> np.ndarray:
        """Embed one query; returns a float32 unit vector."""
        input_ids = _tokenize(self._tokenizer, text).to(self.device)
        return _unit(self._model(input_ids=input_ids).pooler_output)[0]


class Embedder:
    """The full embedding model, on the GPU in half precision when one is available."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        """Load the model, downloading it on first use."""
        transformers_logging.set_verbosity_error()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = _dtype_for(self.device)
        self._tokenizer = _load_cached_first(AutoTokenizer, model_name)
        model = _load_cached_first(AutoModel, model_name, dtype=self._dtype)
        self._model = model.to(self.device).eval()
        self.image_size: int = model.config.vision_config.image_size

    @torch.inference_mode()
    def embed_images(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Embed RGB uint8 frames of ``image_size`` squared; returns float32 unit rows."""
        pixels = _pixels(frames, self.device, self._dtype)
        return _unit(self._model.get_image_features(pixel_values=pixels).pooler_output)

    @torch.inference_mode()
    def embed_text(self, text: str) -> np.ndarray:
        """Embed one query; returns a float32 unit vector."""
        input_ids = _tokenize(self._tokenizer, text).to(self.device)
        return _unit(self._model.get_text_features(input_ids=input_ids).pooler_output)[0]
