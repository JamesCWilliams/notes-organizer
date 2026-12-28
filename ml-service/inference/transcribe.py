from datetime import datetime
from pathlib import Path
import json
from time import perf_counter_ns

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.generation.utils import GenerateBeamEncoderDecoderOutput

from inference.row_filter import RowFilter
from utils.rows import segment_rows

_MODEL_NAME = 'microsoft/trocr-base-handwritten'
_LOCAL_MODEL_DIR = Path(__file__).parent.parent / 'models' / 'trocr-base-handwritten'
_DEBUG_ROOT = Path(__file__).parent.parent / 'debug' / 'transcription'

_model_source = _LOCAL_MODEL_DIR if _LOCAL_MODEL_DIR.exists() else _MODEL_NAME

# Beams searched (and kept) per row
_NUM_BEAMS = 5


def _save_debug_run(
    image: Image.Image,
    strokes: list[list[list[float]]],
    rows: list[Image.Image],
    row_candidates: list[list[dict]],
    row_scores: list[float],
    text: str,
    seg_time: float,
    row_times: list[float]
) -> None:
    """Saves one request's inputs and outputs to a timestamped run directory,
    pairing row_<i>.png with predictions.json['per row'][i]."""
    run_dir = _DEBUG_ROOT / datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f')
    run_dir.mkdir(parents=True, exist_ok=True)

    image.save(run_dir / 'input_image.png')
    with open(run_dir / 'strokes.json', 'w') as file:
        json.dump(strokes, file, indent=4)

    for i, row in enumerate(rows):
        row.save(run_dir / f'row_{i}.png')

    summary = {
        'per row': [
            {
                'prediction': candidates[0]['text'] if candidates else None,
                'confidence': candidates[0]['confidence'] if candidates else None,
                # Below row_filter's threshold the row was read as a drawing and
                # never transcribed; the score is kept so the threshold can be
                # re-tuned against real runs.
                'kept': bool(candidates),
                'text score': round(row_scores[i], 4),
                'transcription time': f'{row_times[i]:.6f} ms',
                'candidates': candidates
            }
            for (i, candidates) in enumerate(row_candidates)
        ],
        'joined': text,
        'segmentation time': f'{seg_time:.6f} ms',
        'total elapsed time': f'{seg_time + sum(row_times):.6f} ms'
    }
    with open(run_dir / 'predictions.json', 'w') as file:
        json.dump(summary, file, indent=4)


class Transcriber:
    """Row-by-row handwriting transcription with TrOCR.

    row_filter is passed in rather than built here so that its SigLIP model can
    be shared with image embedding. With debug on, every transcription dumps its
    inputs and outputs under debug/transcription/.
    """

    def __init__(self, row_filter: RowFilter, debug: bool = False):
        self._row_filter = row_filter
        self._debug = debug
        self._device = torch.device('cpu')

        # The label tells apart the otherwise-identical "Loading weights" bars
        # that transformers prints for each model at startup.
        print(f'Loading TrOCR from {_model_source}...', flush=True)
        self._processor = TrOCRProcessor.from_pretrained(_model_source)
        self._model = VisionEncoderDecoderModel.from_pretrained(_model_source)

    def _run_trocr(self, crop: Image.Image) -> list[dict]:
        """Beam-search decode one row crop.

        Returns one candidate per beam, best first: {'text', 'confidence'}.
        Confidence is exp of the length-normalized sequence log-prob, i.e. the
        geometric mean token probability, in (0, 1].
        """
        inputs = self._processor(images=crop, return_tensors='pt')  # type: ignore
        pixel_values = inputs['pixel_values'].to(self._device)
        out = self._model.generate(  # type: ignore
            pixel_values,
            max_new_tokens=128,
            num_beams=_NUM_BEAMS,
            num_return_sequences=_NUM_BEAMS,
            output_scores=True,
            return_dict_in_generate=True,
        )

        assert isinstance(out, GenerateBeamEncoderDecoderOutput)
        assert out.sequences_scores is not None

        texts = self._processor.batch_decode(out.sequences, skip_special_tokens=True)
        confidences = out.sequences_scores.exp().tolist()
        candidates = [
            {'text': text, 'confidence': round(confidence, 4)}
            for text, confidence in zip(texts, confidences)
        ]

        candidates.sort(key=lambda c: c['confidence'], reverse=True)
        return candidates

    def transcribe(self, image: Image.Image, strokes: list[list[list[float]]]) -> str:
        """Transcribe a canvas, one line of text per handwritten row.

        Returns '' when every row was read as a drawing. Raises StrokeDataError
        on malformed strokes.
        """
        segment_rows_t0 = perf_counter_ns()
        rows = segment_rows(image, strokes)
        segment_rows_t1 = perf_counter_ns()
        seg_time = (segment_rows_t1 - segment_rows_t0) / 1e6

        row_times = []
        row_candidates = []
        row_scores = []
        for row in rows:
            this_row_t0 = perf_counter_ns()
            # Drawings are dropped before transcription, not after: TrOCR reads a
            # doodle as confident nonsense, and skipping it also saves the ~700 ms
            # it would spend doing so.
            keep, score = self._row_filter.looks_like_text(row)
            this_row_candidates = self._run_trocr(row) if keep else []
            this_row_t1 = perf_counter_ns()
            this_row_time = (this_row_t1 - this_row_t0) / 1e6
            row_times.append(this_row_time)
            row_candidates.append(this_row_candidates)
            row_scores.append(score)

        # A rejected row contributes no line at all, so a page of pure drawing
        # transcribes to '' and callers store no text embedding for it.
        text = '\n'.join(
            candidates[0]['text'] for candidates in row_candidates if candidates
        )

        if self._debug:
            _save_debug_run(
                image, strokes, rows, row_candidates, row_scores, text, seg_time, row_times
            )

        return text
