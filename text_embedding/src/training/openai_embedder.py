from typing import Iterable, List

import numpy as np
from openai import OpenAI


class OpenAIEmbedder:
    def __init__(self, model_name: str = "text-embedding-ada-002", batch_size: int = 128):
        self.model_name = model_name
        self.batch_size = batch_size
        self.client = OpenAI()

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        text_list = [x if isinstance(x, str) else str(x) for x in texts]
        all_embeddings: List[List[float]] = []
        total = len(text_list)

        for start in range(0, total, self.batch_size):
            end = min(start + self.batch_size, total)
            batch = text_list[start:end]
            response = self.client.embeddings.create(model=self.model_name, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            all_embeddings.extend([item.embedding for item in ordered])
            print(f"Embedded {end}/{total}")

        return np.asarray(all_embeddings, dtype=np.float32)
