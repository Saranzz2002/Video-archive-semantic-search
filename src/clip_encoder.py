"""CLIP model loading and normalized image/text embedding helpers."""

import torch
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"


class ClipEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = MODEL_ID
        self.processor = CLIPProcessor.from_pretrained(MODEL_ID)
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(self.device)
        self.model.eval()

    @staticmethod
    def _normalize(features):
        return features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    @torch.inference_mode()
    def encode_images(self, images, batch_size=16):
        outputs = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            features = self.model.get_image_features(pixel_values=pixel_values)
            if hasattr(features, "pooler_output"):
                features = features.pooler_output
            outputs.append(self._normalize(features).cpu())
        return torch.cat(outputs, dim=0).numpy()

    @torch.inference_mode()
    def encode_texts(self, texts):
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        features = self.model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        return self._normalize(features).cpu().numpy()
