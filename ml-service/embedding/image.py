"""
Image embeddings of the rendered canvas, via SigLIP.

SigLIP embeds images and text into one shared space, so a typed search query
(embed_query) can be compared directly against stored image vectors. That is
the whole reason for using it over a pure-vision model: cross-modal search
comes for free.

Vectors are unit length (cosine similarity = dot product) and only comparable
to other vectors from this same model, including across the two towers:
embed_query vectors match embed_image vectors, not text.py's.
"""

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

_MODEL_NAME = 'google/siglip-base-patch16-224'
_LOCAL_MODEL_DIR = Path(__file__).parent.parent / 'models' / 'siglip'

# Loaded once at import from models/ if download_models.py has run, otherwise
# from HuggingFace. Same pattern as inference/transcribe.py.
_model_source = str(_LOCAL_MODEL_DIR) if _LOCAL_MODEL_DIR.exists() else _MODEL_NAME


class ImageEmbedder:
    def __init__(self):
        # The bos/eos_token_id warnings printed during this load are harmless: the
        # SigLIP config on the hub carries CLIP's token ids, and we never generate
        # text with it, we only embed.
        print(f'Loading SigLIP from {_model_source}...', flush=True)
        self._processor = AutoProcessor.from_pretrained(_model_source)
        self._model = AutoModel.from_pretrained(_model_source)
        self._model.eval()
    def _package(self, out) -> dict:
        feats = out.pooler_output if hasattr(out, 'pooler_output') else out
        vec = feats[0]
        vec = vec / vec.norm()
        return {
            'model': _MODEL_NAME, 
            'dim': int(vec.shape[0]), 
            'vector': vec.tolist()
        }
    def embed_image(self, image: Image.Image) -> dict:
        inputs = self._processor(images=image.convert('RGB'), return_tensors='pt')
        with torch.no_grad():
            feats = self._model.get_image_features(**inputs)
        return self._package(feats)
    def embed_query(self, text: str) -> dict:
        # SigLIP's text tower was trained with fixed-length padding, so
        # padding='max_length' is required, default padding quietly degrades
        # the embeddings.
        inputs = self._processor(text=text, return_tensors='pt', padding='max_length', truncation=True)
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
        return self._package(feats)
