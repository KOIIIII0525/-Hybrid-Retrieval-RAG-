from __future__ import annotations


class BgeEmbedding:
    type = "bge"

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        device: str | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        sentence_transformer_class = _load_sentence_transformer_class()
        if sentence_transformer_class is None:
            raise RuntimeError(
                "BGE embedding requires sentence-transformers. "
                "Install it with: python -m pip install sentence-transformers"
            )
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.model = sentence_transformer_class(model_name, device=device)
        if hasattr(self.model, "get_embedding_dimension"):
            self.dim = int(self.model.get_embedding_dimension())
        else:
            self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_text(self, text: str) -> list[float]:
        return self.encode_texts([text])[0]


def _load_sentence_transformer_class():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    return SentenceTransformer
