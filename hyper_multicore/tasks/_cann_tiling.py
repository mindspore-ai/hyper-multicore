# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Call the registered CANN Dense MXFP8 tiler from the eager task builder."""

import ctypes
from functools import lru_cache
from hashlib import sha1
from importlib import import_module
import json
import os


_OP = "QuantBatchMatmulV3"
_COMPILE_INFO = b"{}"
_COMPILE_INFO_HASH = sha1(_COMPILE_INFO).hexdigest().encode()
_RUN_INFO_BYTES = 64 * 1024


class _CompileTiler:
    def __init__(self, compile_tiling):
        self.compile = compile_tiling
        self.registered = False

    def tile(self, tbe, inputs, output, attrs, options):
        if not self.registered:
            # Let TBE register built-in and custom OPP libraries in its usual order.
            result = tbe.do_op_tiling(_OP, {}, inputs, [output], attrs=attrs)
            self.registered = True
            return result

        run_info = ctypes.create_string_buffer(_RUN_INFO_BYTES)
        status = json.loads(self.compile(
            _OP.encode(), _COMPILE_INFO, _COMPILE_INFO_HASH,
            json.dumps(inputs).encode(), json.dumps([output]).encode(), json.dumps(attrs).encode(),
            run_info, ctypes.sizeof(run_info), None, json.dumps(options).encode(),
        ))
        if status["ret_code"]:
            raise RuntimeError(f"CANN {_OP} tiling failed: {status['error_messages']}")
        result = json.loads(run_info.value)
        result["tiling_data"] = bytes.fromhex(result["tiling_data"])
        return result


@lru_cache(maxsize=1)
def _compile_tiler(_opp_path, _custom_opp_path):
    try:
        compile_tiling = ctypes.CDLL("libregister.so").DoOpTilingForCompile
    except (OSError, AttributeError):
        return None
    compile_tiling.argtypes = (
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_char_p,
    )
    compile_tiling.restype = ctypes.c_char_p
    return _CompileTiler(compile_tiling)


def _eager_options(tbe):
    try:
        # Graph attributes and the tuning bank are handled by TBE's Python entry.
        if (tbe._RT_BANK_CACHE or tbe.get_op_context() is not None
                or isinstance(tbe.op_context.get_context(), tbe.OpContext)):
            return None
        deterministic = tbe.get_current_build_config("enable_deterministic_mode")
        level = tbe.get_current_build_config("deterministic_level")
    except AttributeError:
        return None
    try:
        level = int(str(level).strip())
    except ValueError:
        level = 0
    return {"op_name": "", "deterministic": deterministic, "deterministic_level": level}


def quant_batch_matmul_tiling(inputs, output, attrs):
    """Resolve a Dense MXFP8 tiling while the caller holds the compile platform lock.

    The BMM builder supplies tensor shapes without constants and integer/boolean
    attributes, so TBE preprocessing leaves these descriptors intact.
    """
    tbe = import_module("tbe.common.utils.op_tiling")
    options = _eager_options(tbe)
    if options is not None:
        tiler = _compile_tiler(os.getenv("ASCEND_OPP_PATH"), os.getenv("ASCEND_CUSTOM_OPP_PATH"))
        if tiler is not None:
            return tiler.tile(tbe, inputs, output, attrs, options)
    return tbe.do_op_tiling(_OP, {}, inputs, [output], attrs=attrs)
