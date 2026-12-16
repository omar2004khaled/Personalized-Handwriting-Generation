"""Local handwritten text OCR using microsoft/trocr-base-handwritten with confidence scoring."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

logger = logging.getLogger("personalscript.local_ocr")

ASCII_ENGLISH_RE = re.compile(r"^[A-Za-z0-9\s\.,;:'\"!\?\-\(\)/&%]+$")


def classify_ocr_sample(
    text: str,
    confidence: float,
    high_conf_threshold: float = 0.75,
    min_english_chars: int = 12,
) -> str:
    """Categorize OCR result without ever marking unverified output as ground truth."""
    cleaned = text.strip()
    alpha_cnt = sum(c.isalpha() for c in cleaned)
    is_ascii_english = bool(ASCII_ENGLISH_RE.match(cleaned)) and alpha_cnt >= 6
    if is_ascii_english and len(cleaned) >= min_english_chars and confidence >= high_conf_threshold:
        return "english_prose_high_conf"
    if len(cleaned) >= 4 and confidence >= 0.45:
        return "needs_review"
    return "low_conf_or_math"


class LocalTrOCR:
    """100% local TrOCR handwritten line recognizer with sequence confidence scoring."""

    def __init__(self, model_repo: str = "microsoft/trocr-base-handwritten", device: str = "cuda") -> None:
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info("Loading local TrOCR model %s on %s (%s)...", model_repo, self.device, self.dtype)
        self.processor = TrOCRProcessor.from_pretrained(model_repo)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_repo,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe_batch(self, image_paths: List[str], max_new_tokens: int = 64) -> List[Tuple[str, float]]:
        """Transcribe a batch of line image paths and return (text, confidence in [0,1])."""
        imgs = [Image.open(p).convert("RGB") for p in image_paths]
        pixel_values = self.processor(images=imgs, return_tensors="pt").pixel_values.to(
            device=self.device, dtype=self.dtype
        )

        outputs = self.model.generate(
            pixel_values,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
        texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)

        # Compute sequence geometric-mean token probability as confidence
        confs: List[float] = []
        if outputs.scores:
            transition_scores = self.model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )
            pad_id = self.processor.tokenizer.pad_token_id
            eos_id = self.processor.tokenizer.eos_token_id
            gen_tokens = outputs.sequences[:, 1:]  # skip decoder start token
            for i in range(len(imgs)):
                valid_probs = []
                for j in range(min(len(transition_scores[i]), len(gen_tokens[i]))):
                    tok_id = int(gen_tokens[i, j].item())
                    if tok_id in (pad_id, eos_id):
                        break
                    lp = float(transition_scores[i, j].item())
                    if np.isfinite(lp):
                        valid_probs.append(float(np.exp(lp)))
                conf = float(np.mean(valid_probs)) if valid_probs else 0.0
                confs.append(round(max(0.0, min(1.0, conf)), 4))
        else:
            confs = [0.0] * len(imgs)

        return [(t.strip(), c) for t, c in zip(texts, confs)]
