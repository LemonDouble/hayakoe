"""HayaKoe용 ONNX Runtime 세션 헬퍼 (CPU 백엔드)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import onnxruntime as ort


# run 이 끝날 때마다 CPU arena 를 줄인다. 그러지 않으면 가장 긴 요청 때 늘어난
# 메모리를 세션마다 계속 보유한다.
SHRINK_ARENA = ort.RunOptions()
SHRINK_ARENA.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")


def create_cpu_session(
    onnx_path: Union[str, Path], cpu_threads: Optional[int],
) -> ort.InferenceSession:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if cpu_threads is not None:
        sess_opts.intra_op_num_threads = cpu_threads
    return ort.InferenceSession(
        str(onnx_path), sess_opts, providers=["CPUExecutionProvider"],
    )
