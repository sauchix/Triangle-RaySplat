from typing import Union
from ...dataset import DatasetCfg
from .decoder import Decoder
from .decoder_triangle import DecoderTriangle, DecoderTriangleCfg

try:
    from .decoder_splatting_cuda import DecoderSplattingCUDA, DecoderSplattingCUDACfg
    DECODERS = {
        "splatting_cuda": DecoderSplattingCUDA,
        "triangle": DecoderTriangle,
    }
    DecoderCfg = Union[DecoderSplattingCUDACfg, DecoderTriangleCfg]
except ImportError:
    DECODERS = {
        "triangle": DecoderTriangle,
    }
    DecoderCfg = DecoderTriangleCfg

def get_decoder(decoder_cfg: DecoderCfg, dataset_cfg: DatasetCfg) -> Decoder:
    return DECODERS[decoder_cfg.name](decoder_cfg, dataset_cfg)