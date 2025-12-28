from pathlib import Path
from typing import Any

import torch


class ModelIO:
    def __init__(self, file_name):
        super().__init__()
        MODEL_PATH = Path("models")
        MODEL_PATH.mkdir(parents=True, exist_ok=True)

        MODEL_NAME = file_name
        self.MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

    def save(self, model):
        print(f"Saving model to: {self.MODEL_SAVE_PATH}")
        torch.save(obj=model.state_dict(), f=self.MODEL_SAVE_PATH)

    def load(self) -> Any:
        path = Path(self.MODEL_SAVE_PATH)
        if path.exists():
            return torch.load(f=self.MODEL_SAVE_PATH)
        else:
            return None
