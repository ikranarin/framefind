"""Turn frames and text queries into comparable unit vectors with SigLIP 2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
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


class Embedder:
    """The embedding model, on the GPU in half precision when one is available."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        """Load the model, downloading it on first use."""
        transformers_logging.set_verbosity_error()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._tokenizer = _load_cached_first(AutoTokenizer, model_name)
        model = _load_cached_first(AutoModel, model_name, dtype=self._dtype)
        self._model = model.to(self.device).eval()
        self.image_size: int = model.config.vision_config.image_size

    @torch.inference_mode()
    def embed_images(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Embed RGB uint8 frames of ``image_size`` squared; returns float32 unit rows."""
        pixels = torch.from_numpy(np.stack(frames)).to(self.device)
        # Same as the model's own preprocessing: scale 0..255 to -1..1.
        pixels = pixels.permute(0, 3, 1, 2).to(self._dtype) / 127.5 - 1
        return self._unit(self._model.get_image_features(pixel_values=pixels).pooler_output)

    @torch.inference_mode()
    def embed_text(self, text: str) -> np.ndarray:
        """Embed one query; returns a float32 unit vector."""
        tokens = self._tokenizer(
            [normalize_query(text)],
            padding="max_length",
            max_length=TEXT_LENGTH,
            truncation=True,
            return_tensors="pt",
        )
        # No attention mask: SigLIP was trained attending to the padding too.
        input_ids = tokens["input_ids"].to(self.device)
        return self._unit(self._model.get_text_features(input_ids=input_ids).pooler_output)[0]

    @staticmethod
    def _unit(vectors: torch.Tensor) -> np.ndarray:
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()
