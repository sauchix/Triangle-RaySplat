from ...dataset import DatasetCfg
from .decoder import Decoder
from .decoder_splatting_cuda import DecoderSplattingCUDA, DecoderSplattingCUDACfg
from .decoder_triangle import DecoderTriangle, DecoderTriangleCfg
from typing import Union

DECODERS = {
    "splatting_cuda": DecoderSplattingCUDA,
    "triangle": DecoderTriangle,
}

DecoderCfg = Union[DecoderSplattingCUDACfg, DecoderTriangleCfg]



def get_decoder(decoder_cfg: DecoderCfg, dataset_cfg: DatasetCfg) -> Decoder:
    return DECODERS[decoder_cfg.name](decoder_cfg, dataset_cfg)
