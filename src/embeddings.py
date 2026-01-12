from __future__ import annotations

import os
from typing import List, Union

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


class BaseEmbedder:
    def embed(self, texts: Union[str, List[str]]) -> List[List[float]]:
        raise NotImplementedError


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = "text-embedding-3-large"):
        load_dotenv()
        self.model = model
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=None,
            max_retries=2,
        )

    def embed(self, texts: Union[str, List[str]]) -> List[List[float]]:
        if isinstance(texts, str):
            inputs = [texts]
        else:
            inputs = list(texts)

        response = self.client.embeddings.create(input=inputs, model=self.model)
        return [item.embedding for item in response.data]


class SentenceTransformersEmbedder(BaseEmbedder):
    def __init__(
        self,
        model: str = "Qwen/Qwen3-Embedding-0.6B",
        use_flash_attention: bool = False,
    ):
        model_kwargs = {}
        tokenizer_kwargs = {}
        if use_flash_attention:
            model_kwargs = None
            tokenizer_kwargs = {"padding_side": "left"}

        self.model = SentenceTransformer(
            model,
            model_kwargs=model_kwargs if model_kwargs else None,
            tokenizer_kwargs=tokenizer_kwargs if tokenizer_kwargs else None,
        )

    def embed(self, texts: Union[str, List[str]]) -> List[List[float]]:
        if isinstance(texts, str):
            inputs = [texts]
        else:
            inputs = list(texts)

        return self.model.encode(inputs, convert_to_numpy=False).tolist()


def build_embedder(backend: str = "openai", model: str = "text-embedding-3-large", use_flash_attention: bool = False) -> BaseEmbedder:
    backend = backend.lower()
    if backend == "sentence-transformers":
        return SentenceTransformersEmbedder(model=model, use_flash_attention=use_flash_attention)
    if backend == "openai":
        return OpenAIEmbedder(model=model)
    raise ValueError(f"Unsupported embedding backend: {backend}")
