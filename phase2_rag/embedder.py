"""Dense text embeddings with a Hugging Face encoder (no sentence-transformers dependency).

bge-small-en-v1.5 : [CLS] pooling, queries prefixed with an instruction (as recommended by BAAI)
all-MiniLM-L6-v2  : mean pooling over non-padding tokens
Vectors are L2-normalised, so inner product == cosine similarity.
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

PRESETS = {
    "BAAI/bge-small-en-v1.5": {"pooling": "cls",
                               "query_prefix": "Represent this sentence for searching relevant passages: "},
    "sentence-transformers/all-MiniLM-L6-v2": {"pooling": "mean", "query_prefix": ""},
}


class Embedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device=None, max_length=512):
        cfg = PRESETS.get(model_name, {"pooling": "mean", "query_prefix": ""})
        self.model_name, self.pooling, self.query_prefix = model_name, cfg["pooling"], cfg["query_prefix"]
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device.startswith("cuda"):
            self.model.half()
        self.max_length = max_length
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts, batch_size=64, is_query=False):
        if isinstance(texts, str):
            texts = [texts]
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state                  # (B, T, d)
            if self.pooling == "cls":
                vec = hidden[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-6)
            vec = torch.nn.functional.normalize(vec.float(), dim=-1)
            out.append(vec.cpu().numpy())
        return np.concatenate(out).astype("float32") if out else np.zeros((0, self.dim), "float32")
