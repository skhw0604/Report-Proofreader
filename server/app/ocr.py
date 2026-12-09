"""OCR engines and runtime selection.

The production default remains Apple Vision. Qwen3-VL LoRA can be enabled with
``PROOFREADER_OCR_ENGINE=qwen`` or evaluated without changing user-visible output with
``PROOFREADER_OCR_ENGINE=shadow``.

All modes share Apple Vision's boxes and :mod:`app.line_merge`, so training, evaluation and
serving use the same physical line boundaries. Qwen is loaded lazily on first use and then kept
resident. Qwen failures and timeouts always fall back to literal Apple Vision output.
"""
from __future__ import annotations

import json
import difflib
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Callable, Protocol

import Quartz
import Vision
from Foundation import NSMakeRange, NSURL
from PIL import Image, ImageOps

from .line_merge import merge_boxes
from .preprocess import has_disallowed_chars, normalize_latin


MODEL_DEFAULT = "mlx-community/Qwen3-VL-2B-Instruct-8bit"
ADAPTER_DEFAULT = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "seed-20260905-hard-strict"
    / "adapter.safetensors"
)
SHADOW_LOG_DEFAULT = Path(__file__).resolve().parents[1] / "ocr_shadow.jsonl"
QWEN_INSTRUCTION = (
    "Transcribe this single line of a child's handwriting exactly as written, "
    "letter for letter, including any misspellings. Output only the line, nothing else."
)
IMAGE_MAX_WIDTH = 1024
WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:[./-]\d+)*")


def _supported_candidate_index(rows: list[dict]) -> int:
    """Prefer a close Vision alternate that stays inside the child-writing alphabet."""
    if not rows or not has_disallowed_chars(rows[0]["text"]):
        return 0
    original = rows[0]["text"]
    def changes_only_unsupported(candidate: str) -> bool:
        # Never swap a child's ordinary letters just to satisfy the alphabet gate.
        return all(
            tag == "equal" or (
                tag != "insert" and any(has_disallowed_chars(char) for char in original[i1:i2])
            )
            for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, original, candidate).get_opcodes()
        )
    return next(
        (
            index for index, row in enumerate(rows[1:], 1)
            if not has_disallowed_chars(row["text"])
            and difflib.SequenceMatcher(None, original, row["text"]).ratio() >= 0.75
            and changes_only_unsupported(row["text"])
        ),
        0,
    )

# Vision이 쪼갠 조각을 실제 줄로 되묶을지. 학습 데이터 생성과 같은 기본값을 사용한다.
_MERGE_LINES = os.environ.get("PROOFREADER_MERGE_LINES", "1") != "0"


class OcrEngine(Protocol):
    mode: str

    def transcribe(self, image_path: str, *, request_id: str | None = None) -> list[str]:
        """Return literal text lines ordered from top to bottom."""
        ...

    def health(self) -> dict:
        """Return non-sensitive runtime diagnostics for ``/health``."""
        ...


def _exif_orientation(path: str) -> int:
    try:
        with Image.open(path) as image:
            return image.getexif().get(274, 1) or 1
    except Exception:
        return 1


def vision_boxes(path: str) -> list[dict]:
    """Run literal Apple Vision OCR and return normalized boxes in Vision coordinates."""
    url = NSURL.fileURLWithPath_(path)
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    if src is None:
        raise ValueError(f"cannot open image: {path}")
    image = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(["en-US"])
    request.setUsesLanguageCorrection_(False)

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_orientation_options_(
        image, _exif_orientation(path), None
    )
    ok, err = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"vision OCR failed: {err}")

    boxes: list[dict] = []
    for observation in request.results():
        candidates = observation.topCandidates_(5)
        if candidates.count() == 0:
            continue
        bbox = observation.boundingBox()
        candidate_rows = []
        for index in range(candidates.count()):
            candidate = candidates.objectAtIndex_(index)
            raw_confidence = getattr(candidate, "confidence", None)
            confidence = raw_confidence() if callable(raw_confidence) else raw_confidence
            candidate_rows.append({
                "text": normalize_latin(str(candidate.string())),
                "confidence": float(confidence) if confidence is not None else None,
            })
        # Vision has no character whitelist. If its first reading contains characters
        # outside the child's writing set, prefer a supported alternate reading of
        # the same observation instead of rejecting the entire page later.
        selected_index = _supported_candidate_index(candidate_rows)
        selected_candidate = candidates.objectAtIndex_(selected_index)
        selected_raw = str(selected_candidate.string())
        words = []
        for match in WORD_RE.finditer(selected_raw):
            word_box, _ = selected_candidate.boundingBoxForRange_error_(
                NSMakeRange(match.start(), match.end() - match.start()), None
            )
            if word_box is None:
                continue
            box = word_box.boundingBox()
            words.append({
                "text": normalize_latin(match.group()),
                "bbox": (box.origin.x, box.origin.y, box.size.width, box.size.height),
                # Vision exposes confidence on the containing recognized observation, not on
                # each substring.  Keep the provenance explicit in the audit schema/UI.
                "confidence": candidate_rows[selected_index]["confidence"],
                "candidates": candidate_rows,
            })
        boxes.append(
            {
                "text": candidate_rows[selected_index]["text"],
                "bbox": (bbox.origin.x, bbox.origin.y, bbox.size.width, bbox.size.height),
                "confidence": candidate_rows[selected_index]["confidence"],
                "candidates": candidate_rows,
                "words": words,
            }
        )
    return boxes


def _logical_lines(boxes: list[dict]) -> list[dict]:
    if _MERGE_LINES:
        return merge_boxes(boxes)
    return [dict(box, source_indices=[index], member_h=box["bbox"][3]) for index, box in enumerate(boxes)]


def _crop_box(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    pad_ref_h: float | None = None,
) -> Image.Image:
    """Crop a normalized Vision box from an EXIF-transposed page with handwriting padding."""
    width, height = image.size
    x, y, box_width, box_height = bbox
    pad_x = box_width * width * 0.03
    pad_y = (pad_ref_h if pad_ref_h is not None else box_height) * height * 0.15
    left = max(0, x * width - pad_x)
    top = max(0, (1 - y - box_height) * height - pad_y)
    right = min(width, (x + box_width) * width + pad_x)
    bottom = min(height, (1 - y) * height + pad_y)
    crop = image.crop((int(left), int(top), int(right), int(bottom))).convert("RGB")
    if crop.width > IMAGE_MAX_WIDTH:
        ratio = IMAGE_MAX_WIDTH / crop.width
        crop = crop.resize((IMAGE_MAX_WIDTH, max(1, int(crop.height * ratio))), Image.Resampling.LANCZOS)
    return crop


def _pad_batch(images: list[Image.Image]) -> list[Image.Image]:
    if not images:
        return []
    target_width = max(image.width for image in images)
    target_height = max(image.height for image in images)
    padded: list[Image.Image] = []
    for image in images:
        canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))
        canvas.paste(image, (0, 0))
        padded.append(canvas)
    return padded


def _clean_generation(value: object) -> str:
    text = value if isinstance(value, str) else getattr(value, "text", str(value))
    return text.strip().splitlines()[0] if text.strip() else ""


def _attach_lora_adapter(model, adapter_path: Path):
    """Attach a locally trained mlx-vlm LoRA adapter with explicit shape validation."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_vlm.trainer.utils import find_all_linear_names, get_peft_model

    config_path = adapter_path.parent / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"adapter config not found: {config_path}")
    config = json.loads(config_path.read_text())
    parameters = config.get("lora_parameters", {})
    rank = int(parameters["rank"])
    scale = float(parameters.get("scale", 2.0))
    dropout = float(parameters.get("dropout", 0.0))
    modules = find_all_linear_names(model.language_model)
    model = get_peft_model(
        model,
        modules,
        rank=rank,
        alpha=rank * scale,
        dropout=dropout,
        verbose=False,
    )
    weights = mx.load(str(adapter_path))
    model_parameters = dict(tree_flatten(model.parameters()))
    missing = set(weights) - set(model_parameters)
    shape_errors = [
        f"{key}: adapter {value.shape} != model {model_parameters[key].shape}"
        for key, value in weights.items()
        if key in model_parameters and value.shape != model_parameters[key].shape
    ]
    if missing or shape_errors:
        detail = []
        if missing:
            detail.append(f"unknown keys {sorted(missing)[:5]}")
        if shape_errors:
            detail.append("; ".join(shape_errors[:5]))
        raise ValueError("LoRA adapter/model mismatch: " + " | ".join(detail))
    model.load_weights(list(weights.items()), strict=False)
    return model


class AppleVisionOcr:
    mode = "vision"

    def __init__(self, *, box_detector: Callable[[str], list[dict]] = vision_boxes):
        self._box_detector = box_detector

    def transcribe_with_metadata(self, image_path: str) -> list[dict]:
        """Return logical Vision lines without discarding confidence or source observations."""
        return _logical_lines(self._box_detector(image_path))

    def transcribe(self, image_path: str, *, request_id: str | None = None) -> list[str]:
        lines = self.transcribe_with_metadata(image_path)
        if request_id:
            from . import ocr_audit
            ocr_audit.record_vision(
                request_id, image_path, lines, engine=type(self).__name__
            )
        return [line["text"] for line in lines]

    def health(self) -> dict:
        return {"mode": self.mode, "engine": type(self).__name__}


class QwenVlLoraOcr:
    """Qwen3-VL LoRA line OCR with lazy, process-resident model state."""

    mode = "qwen"

    def __init__(
        self,
        *,
        model_name: str = MODEL_DEFAULT,
        adapter_path: str | Path = ADAPTER_DEFAULT,
        batch_size: int = 4,
        max_tokens: int = 64,
        instruction: str = QWEN_INSTRUCTION,
        box_detector: Callable[[str], list[dict]] = vision_boxes,
        model_loader: Callable | None = None,
        adapter_attacher: Callable | None = None,
        batch_generator: Callable | None = None,
    ):
        if batch_size < 1:
            raise ValueError("Qwen OCR batch_size must be at least 1")
        self.model_name = model_name
        self.adapter_path = Path(adapter_path).expanduser().resolve()
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.instruction = instruction
        self._box_detector = box_detector
        self._model_loader = model_loader
        self._adapter_attacher = adapter_attacher
        self._batch_generator = batch_generator
        self._model = None
        self._processor = None
        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._loaded_at: float | None = None
        self._load_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            if not self.adapter_path.exists():
                self._load_error = f"adapter not found: {self.adapter_path}"
                raise FileNotFoundError(self._load_error)
            try:
                if self._model_loader is None:
                    from mlx_vlm import load as model_loader
                else:
                    model_loader = self._model_loader
                model, processor = model_loader(
                    self.model_name,
                    processor_config={"trust_remote_code": True},
                )
                attacher = self._adapter_attacher or _attach_lora_adapter
                model = attacher(model, self.adapter_path)
                # Publish only a fully adapted model. A failed attachment must not let the
                # next request silently use the base model and normalize spelling mistakes.
                self._processor = processor
                self._model = model
                self._loaded_at = time.time()
                self._load_error = None
            except Exception as error:
                self._load_error = f"{type(error).__name__}: {error}"
                raise

    def _generate(self, images: list[Image.Image]) -> list[str]:
        self._ensure_loaded()
        if self._batch_generator is None:
            from mlx_vlm import batch_generate as batch_generator
        else:
            batch_generator = self._batch_generator

        output: list[str] = []
        for start in range(0, len(images), self.batch_size):
            chunk = images[start : start + self.batch_size]
            response = batch_generator(
                self._model,
                self._processor,
                images=_pad_batch(chunk),
                prompts=[self.instruction] * len(chunk),
                max_tokens=self.max_tokens,
                verbose=False,
                group_by_shape=True,
            )
            values = response.texts if hasattr(response, "texts") else list(response)
            output.extend(_clean_generation(value) for value in values)
        if len(output) != len(images):
            raise RuntimeError(f"Qwen OCR returned {len(output)} lines for {len(images)} crops")
        return output

    @staticmethod
    def _select_lines(lines: list[dict], generated: list[str]) -> list[dict]:
        """Recover a line when a crop made Qwen read the following Vision line."""
        rows = []
        for index, (line, qwen_text) in enumerate(zip(lines, generated)):
            vision_text = line["text"]
            selected = qwen_text
            selection = "qwen"
            if index + 1 < len(lines) and vision_text.strip():
                current_match = difflib.SequenceMatcher(
                    None, qwen_text.casefold(), vision_text.casefold(), autojunk=False,
                ).ratio()
                next_match = difflib.SequenceMatcher(
                    None, qwen_text.casefold(), lines[index + 1]["text"].casefold(), autojunk=False,
                ).ratio()
                if current_match < 0.55 and next_match >= 0.70 and next_match - current_match >= 0.15:
                    selected = vision_text
                    selection = "vision_adjacent_shift"
            rows.append({
                **line, "text": selected, "vision": vision_text,
                "qwen": qwen_text, "selection": selection,
            })
        return rows

    def transcribe_with_metadata(self, image_path: str) -> list[dict]:
        """Return Qwen text with the Vision source indices used to form each crop."""
        logical_lines = _logical_lines(self._box_detector(image_path))
        if not logical_lines:
            return []
        with Image.open(image_path) as source:
            page = ImageOps.exif_transpose(source).convert("RGB")
            crops = [
                _crop_box(page, line["bbox"], line.get("member_h"))
                for line in logical_lines
            ]
        # MLX generation is not request-thread safe. One resident model serves one page at a time.
        with self._generate_lock:
            generated = self._generate(crops)
        return self._select_lines(logical_lines, generated)

    def transcribe(self, image_path: str, *, request_id: str | None = None) -> list[str]:
        rows = self.transcribe_with_metadata(image_path)
        if request_id:
            from . import ocr_audit
            ocr_audit.record_vision(
                request_id, image_path, rows, engine=type(self).__name__
            )
        return [row["text"] for row in rows]

    def health(self) -> dict:
        return {
            "mode": self.mode,
            "engine": type(self).__name__,
            "model": self.model_name,
            "adapter": str(self.adapter_path),
            "batch_size": self.batch_size,
            "loaded": self._model is not None,
            "loaded_at": self._loaded_at,
            "load_error": self._load_error,
        }


class FallbackOcrEngine:
    """Use Qwen when healthy, but return Vision on timeout, failure, or a backed-up worker."""

    mode = "qwen"

    def __init__(
        self,
        primary: OcrEngine,
        fallback: OcrEngine,
        *,
        timeout_seconds: float = 20.0,
        event_log: str | Path = SHADOW_LOG_DEFAULT,
    ):
        self.primary = primary
        self.fallback = fallback
        self.timeout_seconds = timeout_seconds
        self.event_log = Path(event_log)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-ocr")
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._inflight: Future | None = None
        self._last_fallback_reason: str | None = None

    def _append_event(self, event: dict) -> None:
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self.event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _fallback(self, image_path: str, request_id: str | None, reason: str) -> list[str]:
        self._last_fallback_reason = reason
        self._append_event(
            {"ts": time.time(), "request_id": request_id, "mode": "qwen", "event": "fallback", "reason": reason}
        )
        return self.fallback.transcribe(image_path, request_id=request_id)

    def transcribe(self, image_path: str, *, request_id: str | None = None) -> list[str]:
        with self._lock:
            if self._inflight is not None and not self._inflight.done():
                return self._fallback(image_path, request_id, "primary worker still busy after prior timeout")
            future = self._executor.submit(self.primary.transcribe, image_path, request_id=request_id)
            self._inflight = future
        try:
            result = future.result(timeout=self.timeout_seconds)
            self._last_fallback_reason = None
            return result
        except FutureTimeoutError:
            return self._fallback(image_path, request_id, f"timeout after {self.timeout_seconds:.1f}s")
        except Exception as error:
            return self._fallback(image_path, request_id, f"{type(error).__name__}: {error}")

    def health(self) -> dict:
        primary_health = self.primary.health()
        return {
            **primary_health,
            "mode": self.mode,
            "fallback": type(self.fallback).__name__,
            "timeout_seconds": self.timeout_seconds,
            "primary_busy": self._inflight is not None and not self._inflight.done(),
            "last_fallback_reason": self._last_fallback_reason,
        }


class ShadowOcrEngine:
    """Return Vision immediately and evaluate Qwen asynchronously into a JSONL audit log."""

    mode = "shadow"

    def __init__(
        self,
        visible: OcrEngine,
        shadow: OcrEngine,
        *,
        event_log: str | Path = SHADOW_LOG_DEFAULT,
        max_pending: int = 2,
    ):
        self.visible = visible
        self.shadow = shadow
        self.event_log = Path(event_log)
        self.max_pending = max_pending
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-shadow")
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending = 0
        self._last_error: str | None = None

    def _append_event(self, event: dict) -> None:
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock, self.event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    @staticmethod
    def _metadata(engine: OcrEngine, image_path: str, request_id: str | None = None) -> list[dict]:
        metadata = getattr(engine, "transcribe_with_metadata", None)
        if callable(metadata):
            return metadata(image_path)
        return [
            {"text": text, "source_indices": [index]}
            for index, text in enumerate(engine.transcribe(image_path, request_id=request_id))
        ]

    @staticmethod
    def _edit_distance(left: str, right: str) -> int:
        previous = list(range(len(right) + 1))
        for row, left_char in enumerate(left, 1):
            current = [row]
            for column, right_char in enumerate(right, 1):
                current.append(min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                ))
            previous = current
        return previous[-1]

    @classmethod
    def _comparisons(cls, vision_rows: list[dict], qwen_rows: list[dict]) -> list[dict]:
        qwen_by_source = {
            tuple(row.get("source_indices", [])): row
            for row in qwen_rows
        }
        comparisons = []
        for index, vision in enumerate(vision_rows):
            source_indices = tuple(vision.get("source_indices", []))
            qwen = qwen_by_source.get(source_indices)
            alignment = "source_indices" if qwen is not None else "missing"
            if qwen is None and index < len(qwen_rows):
                qwen = qwen_rows[index]
                alignment = "position"
            vision_text = str(vision.get("text", ""))
            qwen_text = str(qwen.get("text", "")) if qwen else ""
            comparisons.append({
                "line_index": index,
                "source_indices": list(source_indices),
                "vision": vision_text,
                "qwen": qwen_text,
                "exact_match": vision_text == qwen_text,
                "edit_distance": cls._edit_distance(vision_text, qwen_text),
                "aligned": alignment == "source_indices",
                "alignment": alignment,
            })
        return comparisons

    def _run_shadow(
        self,
        data: bytes,
        suffix: str,
        request_id: str | None,
        vision_rows: list[dict],
    ) -> None:
        import tempfile

        started = time.monotonic()
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temporary:
                temporary.write(data)
                temporary.flush()
                qwen_rows = self._metadata(self.shadow, temporary.name, request_id)
            vision_lines = [str(row.get("text", "")) for row in vision_rows]
            qwen_lines = [str(row.get("text", "")) for row in qwen_rows]
            self._last_error = None
            self._append_event(
                {
                    "schema_version": 2,
                    "ts": time.time(),
                    "request_id": request_id,
                    "mode": self.mode,
                    "event": "result",
                    "seconds": round(time.monotonic() - started, 4),
                    "vision": vision_lines,
                    "qwen": qwen_lines,
                    "vision_lines": vision_rows,
                    "qwen_lines": qwen_rows,
                    "comparisons": self._comparisons(vision_rows, qwen_rows),
                }
            )
        except Exception as error:
            self._last_error = f"{type(error).__name__}: {error}"
            self._append_event(
                {
                    "ts": time.time(),
                    "request_id": request_id,
                    "mode": self.mode,
                    "event": "error",
                    "seconds": round(time.monotonic() - started, 4),
                    "error": self._last_error,
                }
            )
        finally:
            with self._state_lock:
                self._pending -= 1

    def transcribe(self, image_path: str, *, request_id: str | None = None) -> list[str]:
        vision_rows = self._metadata(self.visible, image_path, request_id)
        vision_lines = [str(row.get("text", "")) for row in vision_rows]
        data = Path(image_path).read_bytes()
        with self._state_lock:
            if self._pending >= self.max_pending:
                self._append_event(
                    {
                        "ts": time.time(),
                        "request_id": request_id,
                        "mode": self.mode,
                        "event": "dropped",
                        "reason": f"shadow backlog limit {self.max_pending} reached",
                    }
                )
                return vision_lines
            self._pending += 1
        self._executor.submit(
            self._run_shadow,
            data,
            Path(image_path).suffix or ".png",
            request_id,
            vision_rows,
        )
        return vision_lines

    def health(self) -> dict:
        shadow_health = self.shadow.health()
        return {
            **shadow_health,
            "mode": self.mode,
            "visible_engine": type(self.visible).__name__,
            "shadow_engine": type(self.shadow).__name__,
            "pending": self._pending,
            "max_pending": self.max_pending,
            "last_shadow_error": self._last_error,
            "log": str(self.event_log),
        }


def create_ocr_engine(environ: dict[str, str] | None = None) -> OcrEngine:
    """Create the configured process-wide OCR engine.

    Environment variables:

    - ``PROOFREADER_OCR_ENGINE=vision|qwen|shadow`` (default: vision)
    - ``PROOFREADER_QWEN_OCR_MODEL``
    - ``PROOFREADER_QWEN_OCR_ADAPTER``
    - ``PROOFREADER_QWEN_OCR_BATCH`` (default: 4; best p50/p95 on the 10-page benchmark)
    - ``PROOFREADER_QWEN_OCR_TIMEOUT`` (default: 20 seconds, qwen mode only)
    - ``PROOFREADER_OCR_SHADOW_LOG``
    """
    env = os.environ if environ is None else environ
    mode = env.get("PROOFREADER_OCR_ENGINE", "vision").strip().lower()
    if mode not in {"vision", "qwen", "shadow"}:
        raise ValueError("PROOFREADER_OCR_ENGINE must be one of: vision, qwen, shadow")

    vision = AppleVisionOcr()
    if mode == "vision":
        return vision

    qwen = QwenVlLoraOcr(
        model_name=env.get("PROOFREADER_QWEN_OCR_MODEL", MODEL_DEFAULT),
        adapter_path=env.get("PROOFREADER_QWEN_OCR_ADAPTER", str(ADAPTER_DEFAULT)),
        batch_size=int(env.get("PROOFREADER_QWEN_OCR_BATCH", "4")),
        max_tokens=int(env.get("PROOFREADER_QWEN_OCR_MAX_TOKENS", "64")),
    )
    event_log = env.get("PROOFREADER_OCR_SHADOW_LOG", str(SHADOW_LOG_DEFAULT))
    if mode == "shadow":
        return ShadowOcrEngine(
            vision,
            qwen,
            event_log=event_log,
            max_pending=int(env.get("PROOFREADER_QWEN_OCR_SHADOW_MAX_PENDING", "2")),
        )
    return FallbackOcrEngine(
        qwen,
        vision,
        timeout_seconds=float(env.get("PROOFREADER_QWEN_OCR_TIMEOUT", "20")),
        event_log=event_log,
    )
