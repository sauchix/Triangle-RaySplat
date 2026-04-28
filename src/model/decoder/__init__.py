from typing import Union
from ...dataset import DatasetCfg
from .decoder import Decoder
from .decoder_triangle import DecoderTriangle, DecoderTriangleCfg

# DecoderTriangleCUDA depends on the compiled triangle_raysplat extension.
# Import is gated so the rest of the project still loads if the extension
# isn't built yet.
try:
    from .decoder_triangle_cuda import DecoderTriangleCUDA, DecoderTriangleCUDACfg
    _HAS_TRIANGLE_CUDA = True
except ImportError:
    _HAS_TRIANGLE_CUDA = False

try:
    from .decoder_splatting_cuda import DecoderSplattingCUDA, DecoderSplattingCUDACfg
    _HAS_SPLATTING_CUDA = True
except ImportError:
    _HAS_SPLATTING_CUDA = False


# Build the decoder registry from whatever's available
DECODERS = {
    "triangle": DecoderTriangle,
}
_cfg_types = [DecoderTriangleCfg]

if _HAS_TRIANGLE_CUDA:
    DECODERS["triangle_cuda"] = DecoderTriangleCUDA
    _cfg_types.append(DecoderTriangleCUDACfg)

if _HAS_SPLATTING_CUDA:
    DECODERS["splatting_cuda"] = DecoderSplattingCUDA
    _cfg_types.append(DecoderSplattingCUDACfg)

DecoderCfg = Union[tuple(_cfg_types)] if len(_cfg_types) > 1 else _cfg_types[0]


def get_decoder(decoder_cfg: DecoderCfg, dataset_cfg: DatasetCfg) -> Decoder:
    return DECODERS[decoder_cfg.name](decoder_cfg, dataset_cfg)
