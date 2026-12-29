"""Suggest searches that the indexed videos can actually answer."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from framefind.index import FrameIndex

PHRASES = [
    ("a beach with waves", "dalgalı bir kumsal"),
    ("a sunset over the sea", "denizde gün batımı"),
    ("a snowy mountain", "karlı bir dağ"),
    ("a frozen lake in winter", "kışın donmuş bir göl"),
    ("a waterfall", "bir şelale"),
    ("a forest from above", "yukarıdan bir orman"),
    ("a river with boats", "teknelerin olduğu bir nehir"),
    ("a bridge over water", "su üzerinde bir köprü"),
    ("a lighthouse", "bir deniz feneri"),
    ("a castle on a hill", "tepede bir kale"),
    ("city lights at night", "gece şehir ışıkları"),
    ("tall buildings in a city", "şehirde yüksek binalar"),
    ("a crowded street", "kalabalık bir sokak"),
    ("cars on a highway", "otoyolda arabalar"),
    ("a train", "bir tren"),
    ("an airplane", "bir uçak"),
    ("a bicycle", "bir bisiklet"),
    ("a ferris wheel", "bir dönme dolap"),
    ("fireworks", "havai fişekler"),
    ("a concert stage", "bir konser sahnesi"),
    ("a hotel swimming pool", "bir otel havuzu"),
    ("a cat", "bir kedi"),
    ("a dog", "bir köpek"),
    ("a bird by the water", "su kenarında bir kuş"),
    ("a horse", "bir at"),
    ("fish under water", "su altında balıklar"),
    ("a baby smiling", "gülümseyen bir bebek"),
    ("children playing", "oyun oynayan çocuklar"),
    ("people dancing", "dans eden insanlar"),
    ("a birthday cake with candles", "mumlu bir doğum günü pastası"),
    ("a wedding", "bir düğün"),
    ("a christmas tree", "bir yılbaşı ağacı"),
    ("a family dinner", "bir aile yemeği"),
    ("someone cooking", "yemek yapan biri"),
    ("making coffee", "kahve yapan biri"),
    ("a bouquet of flowers", "bir buket çiçek"),
    ("a garden in bloom", "çiçek açmış bir bahçe"),
    ("a football match", "bir futbol maçı"),
    ("someone skiing", "kayak yapan biri"),
    ("someone swimming", "yüzen biri"),
    ("a campfire", "bir kamp ateşi"),
    ("a tent in nature", "doğada bir çadır"),
    ("a person giving a talk", "konuşma yapan biri"),
    ("a computer screen", "bir bilgisayar ekranı"),
    ("a museum", "bir müze"),
    ("a market with fruit", "meyve satılan bir pazar"),
    ("rain on a window", "camda yağmur"),
    ("autumn leaves", "sonbahar yaprakları"),
]
"""Things people film, in English and Turkish."""


@dataclass(frozen=True)
class Suggestion:
    """A search that has a good match in the index."""

    text: str
    language: str


def load_phrase_vectors(
    cache: Path, model_name: str, embed_text: Callable[[str], np.ndarray]
) -> np.ndarray:
    """Return one vector per phrase, computed once per model and kept in ``cache``."""
    key = hashlib.sha256(json.dumps([model_name, PHRASES]).encode()).hexdigest()
    try:
        with np.load(cache) as saved:
            if str(saved["key"]) == key:
                return saved["vectors"]
    except (OSError, ValueError, KeyError, EOFError):
        pass  # missing or unreadable: compute it again
    vectors = np.stack([embed_text(english) for english, _ in PHRASES])
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez(temporary, key=key, vectors=vectors)
    os.replace(temporary, cache)
    return vectors


def suggest(
    index: FrameIndex, phrase_vectors: np.ndarray, min_score: float, count: int
) -> list[Suggestion]:
    """Pick up to ``count`` phrases that match the index well, from as many videos as possible.

    English and Turkish alternate, to show that both work.
    """
    best = []
    for phrase, vector in zip(PHRASES, phrase_vectors, strict=True):
        hits = index.search(vector, 1)
        if hits and hits[0].score >= min_score:
            best.append((hits[0].score, hits[0].sha256, phrase))
    best.sort(key=lambda match: -match[0])
    per_video: dict[str, int] = {}
    ranked = []
    for _, sha256, phrase in best:
        ranked.append((per_video.get(sha256, 0), phrase))
        per_video[sha256] = per_video.get(sha256, 0) + 1
    # Every video's best phrase first, then every video's second best, and so on.
    chosen = [phrase for _, phrase in sorted(ranked, key=lambda item: item[0])][:count]
    return [
        Suggestion(phrase[position % 2], ("en", "tr")[position % 2])
        for position, phrase in enumerate(chosen)
    ]
