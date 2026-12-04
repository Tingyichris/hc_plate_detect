import base64
import os
from dataclasses import dataclass

import cv2
import numpy as np
import requests


@dataclass
class InferenceConfiguration:
    confidence_threshold: float | None = None
    iou_threshold: float | None = None
    api_key_transport: str | None = None


class InferenceHTTPClient:
    def __init__(self, api_url: str, api_key: str | None = None):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.config = InferenceConfiguration()

    def configure(self, configuration: InferenceConfiguration):
        self.config = configuration

    def infer(self, image, model_id: str):
        image_data = _image_to_base64(image)
        response = requests.post(
            f"{self.api_url}/{model_id.lstrip('/')}",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Authorization": f"Bearer {self.api_key}",
            },
            data=image_data,
            timeout=120,
        )
        response.raise_for_status()
        return response.json()


def _image_to_base64(image) -> str:
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as file:
            return base64.b64encode(file.read()).decode("ascii")

    if isinstance(image, np.ndarray):
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Could not encode numpy image for inference.")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    raise TypeError(f"Unsupported image input: {type(image)!r}")
