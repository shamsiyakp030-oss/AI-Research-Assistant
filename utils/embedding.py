"""
utils/embedding.py

High-performance embedding generator for AI Research Assistant.
Optimized for CPU/GPU and compatible with generate_embeddings.py.
"""

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingGenerator:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = None,
    ):

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print("=" * 60)
        print("Loading Embedding Model")
        print("=" * 60)
        print("Model :", model_name)
        print("Device:", self.device)

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
        )

        # Latest API
        self.dimension = self.model.get_embedding_dimension()

        print("Embedding Dimension:", self.dimension)
        print("=" * 60)

    @property
    def embedding_dimension(self):
        """
        Backward compatibility.
        """
        return self.dimension

    def encode(
        self,
        texts: List[str],
        batch_size: int = 256,
        normalize: bool = True,
        progress: bool = False,
    ) -> np.ndarray:

        texts = [
            str(t).strip()
            for t in texts
            if str(t).strip()
        ]

        if len(texts) == 0:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=progress,
        )

        return embeddings.astype(np.float32)

    def encode_dataframe(
        self,
        dataframe: pd.DataFrame,
        text_column: str = "chunk_text",
        batch_size: int = 256,
    ) -> np.ndarray:

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if text_column not in dataframe.columns:
            raise ValueError(
                f"Missing column: {text_column}"
            )

        dataframe = dataframe.copy()

        dataframe = dataframe.dropna(
            subset=[text_column]
        )

        dataframe[text_column] = (
            dataframe[text_column]
            .astype(str)
            .str.strip()
        )

        dataframe = dataframe[
            dataframe[text_column] != ""
        ]

        return self.encode(
            dataframe[text_column].tolist(),
            batch_size=batch_size,
        )

    def encode_single(
        self,
        text: str,
    ) -> np.ndarray:

        return self.encode(
            [text],
            batch_size=1,
        )[0]


def save_embeddings(
    embeddings: np.ndarray,
    output_file: str,
):

    output_path = Path(output_file)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        output_path,
        embeddings.astype(np.float32),
    )


def load_embeddings(
    embedding_file: str,
) -> np.ndarray:

    return np.load(
        embedding_file,
    ).astype(np.float32)