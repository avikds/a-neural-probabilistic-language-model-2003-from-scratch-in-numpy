"""TinyStories data loader for the NPLM scaffold.

The scaffold expects this module to provide::

    corpus = dml_data.load("tinystories")
    for story in corpus.stories:
        ...

By default, stories are streamed in dataset order from the public
``roneneldan/TinyStories`` dataset on Hugging Face. Streaming avoids
fetching the entire multi-gigabyte dataset when the scaffold only needs
the first 300,000 tokens.

For offline use, set ``DML_TINYSTORIES_FILE`` to a UTF-8 text file. The
local file may contain one story per line, stories separated by blank
lines, or stories separated by the ``<|endoftext|>`` marker.

Dependency for remote loading:
    python -m pip install datasets
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Iterator, Optional


_DATASET_ID = "roneneldan/TinyStories"
_DEFAULT_SPLIT = "train"
_END_OF_STORY = "<|endoftext|>"


class Corpus:
    """Small container exposing an iterable through the ``stories`` attribute."""

    def __init__(self, stories: Iterable[str], source: str) -> None:
        self.stories = stories
        self.source = source


def _iter_local_stories(path: Path) -> Iterator[str]:
    """Yield stories from a UTF-8 file without reading the whole file at once.

    A story ends at a blank line or at ``<|endoftext|>``. This supports
    simple one-story-per-line files as well as marker-separated exports.
    """
    buffer: list[str] = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            # A blank line ends a buffered story.
            if not line.strip():
                if buffer:
                    story = "\n".join(buffer).strip()
                    if story:
                        yield story
                    buffer.clear()
                continue

            # Also support files in which stories are separated by the
            # common Hugging Face text-dataset end-of-text marker.
            pieces = line.split(_END_OF_STORY)
            for index, piece in enumerate(pieces):
                piece = piece.strip()
                if piece:
                    buffer.append(piece)

                if index < len(pieces) - 1:
                    story = "\n".join(buffer).strip()
                    if story:
                        yield story
                    buffer.clear()

    if buffer:
        story = "\n".join(buffer).strip()
        if story:
            yield story


def _iter_huggingface_stories(dataset: Iterable[dict]) -> Iterator[str]:
    """Extract non-empty story text from streamed Hugging Face rows."""
    for row_number, row in enumerate(dataset):
        if not isinstance(row, dict):
            raise TypeError(
                f"TinyStories row {row_number} was expected to be a dictionary, "
                f"but received {type(row).__name__}."
            )

        story = row.get("text")
        if story is None:
            # Keep the error close to the source so a schema change is clear.
            raise KeyError(
                "The TinyStories dataset row has no 'text' column. "
                f"Available columns: {', '.join(row.keys())}"
            )

        if not isinstance(story, str):
            raise TypeError(
                f"TinyStories row {row_number} has a non-string 'text' value."
            )

        story = story.strip()
        if story:
            yield story


def load(
    name: str = "tinystories",
    *,
    split: str = _DEFAULT_SPLIT,
    local_path: Optional[str] = None,
) -> Corpus:
    """Load a TinyStories corpus using the interface expected by scaffold.py.

    Args:
        name: Dataset name. The scaffold uses ``"tinystories"``.
        split: Hugging Face split to stream (defaults to ``"train"``).
        local_path: Optional UTF-8 text file. If omitted, the function
            checks the ``DML_TINYSTORIES_FILE`` environment variable and
            otherwise streams the public Hugging Face dataset.

    Returns:
        Corpus: An object whose ``stories`` attribute is an iterator of
        story strings. The iterator preserves source order and is intended
        to be consumed once, as ``scaffold.py`` does.

    Raises:
        ValueError: If an unsupported dataset name or empty split is given.
        FileNotFoundError: If the requested local file does not exist.
        ImportError: If remote loading is requested but ``datasets`` is
            not installed.
    """
    normalized_name = name.strip().lower()
    if normalized_name not in {"tinystories", "tiny_stories"}:
        raise ValueError(
            f"Unsupported dataset {name!r}. This module supports 'tinystories'."
        )

    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string.")

    selected_path = local_path or os.environ.get("DML_TINYSTORIES_FILE")
    if selected_path:
        path = Path(selected_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"TinyStories text file was not found: {path}\n"
                "Check the path or unset DML_TINYSTORIES_FILE to use remote loading."
            )
        return Corpus(_iter_local_stories(path), source=str(path.resolve()))

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Remote TinyStories loading requires the Hugging Face 'datasets' package.\n"
            "Install it with:\n"
            "    python -m pip install datasets\n"
            "Then run scaffold.py again. Alternatively, set DML_TINYSTORIES_FILE "
            "to a local UTF-8 TinyStories text file."
        ) from exc

    # Streaming keeps the data lazy: the full dataset is not downloaded
    # before iteration, and scaffold.py stops after collecting its quota.
    dataset = load_dataset(
        _DATASET_ID,
        split=split,
        streaming=True,
    )

    return Corpus(
        _iter_huggingface_stories(dataset),
        source=f"huggingface:{_DATASET_ID}:{split}",
    )
