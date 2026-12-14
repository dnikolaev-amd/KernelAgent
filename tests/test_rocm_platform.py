# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ROCm platform wiring that must hold without an AMD GPU."""

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import ROCmRooflineAnalyzer
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationOrchestrator,
    profiler_is_rocm,
    should_disable_profiling,
    should_profile_final_kernel,
)
from triton_kernel_agent.platform.registry import registry
from triton_kernel_agent.platform.rocm import ROCmKernelProfilerWrapper
from rocm_helpers import _clear_visible_cus_cache  # noqa: F401


_ROCM_COMPONENTS = (
    "verifier",
    "benchmarker",
    "worker_runner",
    "specs_provider",
    "profiler",
    "roofline_analyzer",
    "bottleneck_analyzer",
    "rag_prescriber",
)


def test_registry_lists_rocm_for_every_component():
    for component in _ROCM_COMPONENTS:
        assert "rocm" in registry.list_implementations(component)


def test_registry_profiler_is_the_wrapper():
    profiler = registry.create("profiler", "rocm")
    assert isinstance(profiler, ROCmKernelProfilerWrapper)
    assert profiler.platform == "rocm"
    assert profiler_is_rocm(profiler)
    assert profiler_is_rocm(SimpleNamespace(platform="cuda")) is False


def test_ncu_bin_path_is_accepted_as_rocprof_binary():
    profiler = ROCmKernelProfilerWrapper(ncu_bin_path="/opt/rocm/bin/rocprofv3")
    assert profiler._rocprof_bin_path == "/opt/rocm/bin/rocprofv3"
    explicit = ROCmKernelProfilerWrapper(
        rocprof_bin_path="/usr/bin/rocprof",
        ncu_bin_path="/usr/bin/ncu",
    )
    assert explicit._rocprof_bin_path == "/usr/bin/rocprof"


def test_synthetic_mode_is_rocm_only():
    rocm = SimpleNamespace(platform="rocm")
    cuda = SimpleNamespace(platform="nvidia")
    assert should_disable_profiling(rocm, profiling_available=False)
    assert should_disable_profiling(rocm, profiling_available=True) is False
    assert should_disable_profiling(cuda, profiling_available=False) is False


def test_failed_rocm_baseline_disables_profiling(tmp_path):
    import logging

    problem = tmp_path / "problem.py"
    problem.write_text("def problem():\n    return 1\n")
    calls = {"n": 0}

    def profile_kernel(*_args, **_kwargs):
        calls["n"] += 1

    def run(platform: str) -> int:
        calls["n"] = 0
        orchestrator = OptimizationOrchestrator(
            profiler=SimpleNamespace(platform=platform, profile_kernel=profile_kernel),
            benchmarker=SimpleNamespace(),
            bottleneck_analyzer=SimpleNamespace(),
            verification_worker=SimpleNamespace(),
            prompt_manager=SimpleNamespace(
                render_kernel_optimization_prompt=lambda **_kwargs: "prompt"
            ),
            provider=SimpleNamespace(),
            model="m",
            high_reasoning_effort=False,
            kernel_file=tmp_path / "kernel.py",
            gpu_specs={},
            pytorch_baseline_time=1.0,
            artifact_dir=tmp_path,
            output_dir=tmp_path,
            logger=logging.getLogger(f"baseline-{platform}"),
            roofline_analyzer=SimpleNamespace(reset_history=lambda: None),
        )
        orchestrator._generate_optimized_kernel = lambda *_a, **_k: None  # type: ignore[method-assign]
        orchestrator._finalize_results = lambda *_a, **_k: (False, "", {})  # type: ignore[method-assign]
        orchestrator.optimize_kernel(
            "def kernel_function():\n    return 1\n",
            problem,
            ["def test():\n    pass\n"],
            known_kernel_time=1.0,
            max_opt_rounds=1,
        )
        return calls["n"]

    assert run("rocm") == 1
    assert run("nvidia") == 2


def test_strategy_all_skips_vendor_configs():
    from examples.run_opt_manager import _all_strategies, _discover_strategies

    discovered = _discover_strategies()
    selected = _all_strategies()
    assert "beam_search" in selected
    assert "greedy" in selected
    assert "amd" not in selected
    assert "nvidia" not in selected
    assert "amd" in discovered
    assert "nvidia" in discovered


def test_yaml_platform_kwargs_select_rocprof_binary(tmp_path, monkeypatch):
    gpu_name = "AMD Instinct MI300X"
    rocprof_bin_path = "/path/to/rocprofv3"
    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("rocm", [0]),
    )
    monkeypatch.setattr(
        "triton_kernel_agent.opt_worker.get_model_provider",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.ROCmAcceleratorSpecsProvider.get_specs",
        lambda _self, device_name=None: {"name": device_name},
    )
    cfg = tmp_path / "amd.yaml"
    cfg.write_text(
        f"""\
strategy: greedy
num_workers: 1
gpu_name: {gpu_name}
target_platform: rocm
platform:
  verifier: noop
  benchmarker: noop
  worker_runner: noop
  profiler: rocm
  specs_provider: rocm
platform_kwargs:
  rocprof_bin_path: {rocprof_bin_path}
"""
    )
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.opt_worker import OptimizationWorker

    manager = OptimizationManager(
        config=str(cfg),
        log_dir=tmp_path / "logs",
        gpu_ids=[0],
    )
    assert manager.worker_kwargs["gpu_name"] == gpu_name
    assert manager._mgr_profiler._rocprof_bin_path == rocprof_bin_path

    # OptimizationWorker always constructs Benchmark, and that module imports
    # torch. CI does not install torch, so stand in for the class.
    benchmark_mod = ModuleType(
        "triton_kernel_agent.opt_worker_component.benchmarking.benchmark"
    )

    class _Benchmark:
        def __init__(self, *_args, **_kwargs):
            pass

    benchmark_mod.Benchmark = _Benchmark
    monkeypatch.setitem(
        sys.modules,
        "triton_kernel_agent.opt_worker_component.benchmarking.benchmark",
        benchmark_mod,
    )

    worker = OptimizationWorker(
        worker_id=0,
        workdir=tmp_path / "worker",
        log_dir=tmp_path / "worker-logs",
        **manager.worker_kwargs,
    )
    assert worker.gpu_name == gpu_name
    assert worker.profiler._rocprof_bin_path == rocprof_bin_path


def test_rocm_worker_process_pins_and_forces_target_platform(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.worker_runner import rocm_worker_process

    constructed: dict = {}

    class FakeWorker:
        def __init__(self, **kwargs):
            constructed.update(kwargs)

        def optimize_kernel(self, **kwargs):
            return True, "kernel", {"best_time_ms": 1.0}

    monkeypatch.setattr("triton_kernel_agent.opt_worker.OptimizationWorker", FakeWorker)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    shared = {"target_platform": "cuda"}
    problem = tmp_path / "problem.py"
    problem.write_text("def ref():\n    return 0\n")
    workdir = tmp_path / "work"
    queued: list = []

    rocm_worker_process(
        0,
        "def kernel():\n    return 0\n",
        1.0,
        "parent",
        problem,
        [],
        workdir,
        workdir / "logs",
        SimpleNamespace(put=queued.append),
        None,
        None,
        1.0,
        0,
        "model",
        False,
        None,
        shared,
        [],
        [],
        None,
        3,
    )

    assert shared["target_platform"] == "cuda"
    assert constructed["target_platform"] == "rocm"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "ROCR_VISIBLE_DEVICES" not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "3"
    assert queued and queued[0]["success"] is True


def test_baseline_specs_come_from_detection(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_manager import (
        OptimizationManager,
        _specs_for_baseline,
    )

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm.detect_amd_gpu_name",
        lambda: "AMD Instinct MI350X",
    )
    detected = _specs_for_baseline(None, rocm=True)
    assert detected is not None
    assert detected["name"] == "AMD Instinct MI350X"

    class MemoryOnlyProfiler:
        def profile_kernel(self, kernel_file, problem_file, round_num):
            return SimpleNamespace(
                metrics={
                    "valu_utilization_pct": 20.0,
                    "memory_bound_pct": 80.0,
                }
            )

    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    logger = logging.getLogger("baseline-specs-test")
    handler = _Capture()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    manager = SimpleNamespace(
        worker_kwargs={"target_platform": "rocm"},
        _hide_caller_cuda_mask=True,
        log_dir=tmp_path,
        _baseline_profile_cache={},
        logger=logger,
        _mgr_profiler=MemoryOnlyProfiler(),
        _mgr_roofline=ROCmRooflineAnalyzer(),
    )
    parent = SimpleNamespace(
        program_id="parent", kernel_code="def kernel():\n    pass\n"
    )
    try:
        OptimizationManager._populate_baseline_cache_uncached(
            manager, [{"parent": parent}], tmp_path / "problem.py", 1
        )
    finally:
        logger.removeHandler(handler)
    assert manager._baseline_profile_cache["parent"]["bottleneck"] == "unknown"
    assert any("SOL not measured" in message for message in messages)
    assert not any("0.0% SOL" in message for message in messages)


def test_unknown_device_id_stops_baseline_cache(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    DEVICE_ID: 0x738e\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )

    class Profiler:
        def profile_kernel(self, kernel_file, problem_file, round_num):
            return SimpleNamespace(
                metrics={"fetch_size_kb": 4194304, "duration_ms": 2.4}
            )

    manager = SimpleNamespace(
        worker_kwargs={"target_platform": "rocm"},
        _hide_caller_cuda_mask=False,
        log_dir=tmp_path,
        _baseline_profile_cache={},
        logger=logging.getLogger("unknown-device-test"),
        _mgr_profiler=Profiler(),
        _mgr_roofline=ROCmRooflineAnalyzer(),
    )
    parent = SimpleNamespace(
        program_id="parent", kernel_code="def kernel():\n    pass\n"
    )
    with pytest.raises(ValueError, match="0x738e"):
        OptimizationManager._populate_baseline_cache_uncached(
            manager, [{"parent": parent}], tmp_path / "problem.py", 1
        )
    assert manager._baseline_profile_cache == {}


def test_pin_rocm_worker_unsets_cuda_visible_devices(monkeypatch):
    from triton_kernel_agent.platform.rocm import _pin_rocm_visible_devices

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    _pin_rocm_visible_devices(2)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "ROCR_VISIBLE_DEVICES" not in os.environ
    assert os.environ["HIP_VISIBLE_DEVICES"] == "2"


def test_vendor_runners_share_the_process_pool(tmp_path):
    import logging

    from triton_kernel_agent.platform.nvidia import NvidiaWorkerRunner
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner
    from triton_kernel_agent.platform.worker_runner import (
        nvidia_worker_process,
        rocm_worker_process,
    )

    def runner(cls):
        return cls(
            log_dir=tmp_path,
            logger=logging.getLogger("worker-target"),
            benchmark_lock=None,
            profiling_semaphore=None,
            openai_model="model",
            high_reasoning_effort=False,
            bottleneck_override=None,
            worker_kwargs={},
        )

    assert runner(ROCmWorkerRunner).worker_target is rocm_worker_process
    assert runner(NvidiaWorkerRunner).worker_target is nvidia_worker_process


def test_final_profile_runs_on_nvidia_when_sol_profile_failed():
    nvidia = SimpleNamespace(platform="nvidia")
    rocm = SimpleNamespace(platform="rocm")
    assert should_profile_final_kernel(nvidia, 1, True)
    assert should_profile_final_kernel(rocm, 1, True)
    assert should_profile_final_kernel(rocm, 1, False) is False
    assert should_profile_final_kernel(nvidia, 0, True) is False
