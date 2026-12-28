"""
Stroke embeddings: what the note looked like to draw, rather than what it says
(text.py) or how the page looks (image.py).

The model is a TorchScript artifact exported from the training project, loaded
with torch.jit.load, no model class is needed here, which is what lets the
service stay on CPU-only torch while training uses CUDA.

Preprocessing is imported from the training project rather than reimplemented.
That import path is load-bearing: a note embedded here must be preprocessed
exactly the way training data was, and a divergence would degrade embeddings
silently. See training/README.md, "the preprocessing contract".

Unlike the other two encoders, this one is optional: if no model has been
exported yet, embed returns None and the service runs without it.
"""

import json
import sys
from pathlib import Path

import torch

_SERVICE_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_ROOT = _SERVICE_ROOT.parent / 'training'
_MODELS_DIR = _SERVICE_ROOT / 'models'


class StrokeEmbedder:
    def __init__(self):
        self._model = None
        self._meta: dict = {}

        # Newest export wins, so retraining to stroke-encoder-v3 is picked up by
        # dropping the folder in, no code change.
        candidates = sorted(_MODELS_DIR.glob('stroke-encoder-*'), reverse=True)
        if not candidates:
            print('No stroke encoder exported; stroke embeddings disabled.', flush=True)
            return
        if not _TRAINING_ROOT.exists():
            print(f'{_TRAINING_ROOT} missing; stroke embeddings disabled.', flush=True)
            return
        model_dir = candidates[0]

        if str(_TRAINING_ROOT) not in sys.path:
            sys.path.insert(0, str(_TRAINING_ROOT))
        from stroke_encoder.prep import PREP_VERSION, pad_batch, prepare
        self._prepare = prepare
        self._pad_batch = pad_batch

        self._meta = json.loads((model_dir / 'meta.json').read_text())
        if self._meta.get('prep_version') != PREP_VERSION:
            raise RuntimeError(
                f'{model_dir.name} was trained with prep {self._meta.get("prep_version")}, '
                f'but training/ is now {PREP_VERSION}. Re-export or retrain, '
                f'embedding with mismatched preprocessing fails silently.'
            )

        print(f'Loading stroke encoder from {model_dir}...', flush=True)
        self._model = torch.jit.load(str(model_dir / 'model.pt'), map_location='cpu')
        self._model.eval()

    @property
    def available(self) -> bool:
        """False when no encoder is loaded, in which case embed returns None."""
        return self._model is not None

    def embed(self, strokes) -> dict | None:
        """Embed raw strokes as a unit-length vector.

        Returns None when no encoder is available, or when the strokes contain
        no usable points.
        """
        if self._model is None:
            return None

        features = self._prepare(strokes)
        if not len(features):
            return None

        values, mask = self._pad_batch([features], self._meta.get('max_points', 256))
        with torch.no_grad():
            vector = self._model(torch.from_numpy(values), torch.from_numpy(mask))[0]

        return {
            'model': self._meta['model'],
            'dim': int(vector.shape[0]),
            'vector': vector.tolist(),
        }
