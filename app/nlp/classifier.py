import json
from pathlib import Path
from typing import Tuple
import joblib
import numpy as np
from app.api.schemas import ComplaintCategory, ConfidenceLevel
from app.nlp.extractor import normalize_text


class UrbanComplaintClassifier:
    def __init__(
        self,
        model_path: str = "models/lora_classifier.joblib",
        metadata_path: str = "models/model_metadata.json",
    ) -> None:
        self.model = joblib.load(Path(model_path))
        with open(Path(metadata_path), "r", encoding="utf-8") as f:
            metadata = json.load(f)

        thresholds = metadata.get("confidence_thresholds", {})
        self.high_threshold: float = float(thresholds.get("high", 0.56))
        self.intermediate_threshold: float = float(thresholds.get("intermediate", 0.37))

    def predict(self, text: str) -> Tuple[ComplaintCategory, float, ConfidenceLevel]:
        cleaned_text = normalize_text(text) or text
        probs = self.model.predict_proba([cleaned_text])[0]
        classes = self.model.classes_
        best_idx = int(np.argmax(probs))

        raw_label = str(classes[best_idx])
        confidence = round(float(probs[best_idx]), 4)

        try:
            category = ComplaintCategory(raw_label)
        except ValueError:
            category = ComplaintCategory.OUTROS

        if confidence >= self.high_threshold:
            level = ConfidenceLevel.ALTA
        elif confidence >= self.intermediate_threshold:
            level = ConfidenceLevel.INTERMEDIARIA
        else:
            level = ConfidenceLevel.BAIXA

        return category, confidence, level