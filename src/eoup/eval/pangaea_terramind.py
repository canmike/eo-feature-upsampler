"""PANGAEA ``Encoder`` wrapping our frozen TerraMind adapter (steps 1.1 and 1.14).

Run PANGAEA with the ``*_wo_norm`` preprocessing so that PANGAEA's ``BandFilter`` passes the
task's raw bands through unchanged; band mapping, unit scaling and TerraMind standardization
happen in ``eoup.encoders.terramind`` (D6), identical to our cached features.
"""

from __future__ import annotations

from logging import Logger

import torch
import yaml
from pangaea.encoders.base import Encoder

from eoup.data.tasks import TASKS
from eoup.encoders.terramind import EMBED_DIM, TerraMindEncoder
from eoup.paths import PANGAEA_ROOT


class TerraMindPangaea(Encoder):
    """TerraMind v1 for PANGAEA decoders. ``subset`` is one of S1, S2, S1+S2."""

    def __init__(self, size: str, task: str, subset: str, output_layers: list[int],
                 input_size: int = 224, **_: object):
        spec = TASKS[task]
        data_bands = yaml.safe_load((PANGAEA_ROOT / "configs" / "dataset" / f"{task}.yaml").read_text())["bands"]
        input_bands: dict[str, list[str]] = {}
        if "S2" in subset:
            input_bands["optical"] = list(spec.s2_bands)
        if "S1" in subset:
            input_bands["sar"] = [data_bands["sar"][i] for i in spec.s1_channels]
        dim = EMBED_DIM[size]
        super().__init__(model_name=f"terramind_v1_{size}", input_bands=input_bands, input_size=input_size,
                         embed_dim=dim, output_layers=list(output_layers), output_dim=dim,
                         multi_temporal=False, multi_temporal_output=False, pyramid_output=False,
                         encoder_weights="", download_url="")
        self.spec = spec
        modalities = tuple(m for m in (spec.s2_modality, spec.s1_modality) if m is not None)
        self.terramind = TerraMindEncoder(size, modalities=modalities)

    def download_model(self) -> None:  # weights come from the Hugging Face cache via TerraTorch
        pass

    def load_encoder_weights(self, logger: Logger) -> None:
        logger.info(f"{self.model_name}: pretrained weights loaded by TerraTorch")

    def forward(self, image: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        # Segmentation decoders drop the time axis; regression decoders pass (B, C, 1, H, W).
        image = {k: v[:, :, 0] if v.dim() == 5 else v for k, v in image.items()}
        inputs = {}
        if "optical" in image:
            inputs[self.spec.s2_modality] = (image["optical"] * self.spec.s2_scale, self.spec.s2_bands)
        if "sar" in image:
            inputs[self.spec.s1_modality] = (image["sar"], ("VV", "VH"))
        return self.terramind(inputs, layers=tuple(self.output_layers))
