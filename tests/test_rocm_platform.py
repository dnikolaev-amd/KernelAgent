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
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from kernel_perf_agent.kernel_opt.diagnose_prompt.gpu_specs import get_gpu_specs
from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
    _format_gpu_specs,
)
from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import (
    _merge_rocprof_outputs,
    _run_rocprof_pmc,
    _run_rocprof_stats,
    _run_rocprofv3_pmc_passes,
    profile_triton_kernel_rocm,
)
from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
    ROCmRooflineAnalyzer,
    ROCmRooflineConfig,
    with_peak_specs,
)
from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import (
    OptimizationOrchestrator,
    _get_triton_kernel_metrics,
    profiler_is_rocm,
    should_disable_profiling,
    should_profile_final_kernel,
)
from triton_kernel_agent.platform.nvidia import NvidiaRooflineAnalyzer
from triton_kernel_agent.platform.registry import registry
from triton_kernel_agent.platform.rocm import (
    ROCmKernelProfilerWrapper,
    ROCmRooflineAnalyzerWrapper,
)
from triton_kernel_agent.platform_config import get_platform, resolve_test_timeout_s
from triton_kernel_agent.prompt_manager import PromptManager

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

_FLAT_ROCM_METRICS = {
    "compute_sol_pct": 70.0,
    "memory_sol_pct": 20.0,
    "valu_utilization_pct": 70.0,
    "memory_bound_pct": 20.0,
    "tcc_cache_hit_rate_pct": 90.0,
    "_raw_counters": {"SQ_INSTS_VALU": 7},
}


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


def test_roofline_accepts_shared_ncu_metrics_keyword():
    wrapper = ROCmRooflineAnalyzerWrapper()
    result = wrapper.analyze(ncu_metrics=_FLAT_ROCM_METRICS)
    assert result.efficiency_pct == 70.0
    assert result.bottleneck == "compute"


def test_roofline_rejects_scalar_metrics():
    analyzer = ROCmRooflineAnalyzer()
    with pytest.raises(TypeError):
        analyzer.analyze(ncu_metrics=70.0)  # type: ignore[arg-type]


def test_flat_rocprof_metrics_are_not_unwrapped_to_a_scalar():
    flat = _get_triton_kernel_metrics(_FLAT_ROCM_METRICS)
    assert isinstance(flat, dict)
    assert flat["compute_sol_pct"] == 70.0
    assert "_raw_counters" not in flat

    nested = _get_triton_kernel_metrics(
        {
            "void at::add": {"compute_sol_pct": 1.0},
            "triton_kernel": {"compute_sol_pct": 40.0},
        }
    )
    assert nested == {"compute_sol_pct": 40.0}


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


def test_timeout_default_is_platform_specific():
    assert resolve_test_timeout_s(None, "cuda") == 30
    assert resolve_test_timeout_s(None, "xpu") == 30
    assert resolve_test_timeout_s(None, "rocm") == 300
    assert resolve_test_timeout_s(30, "rocm") == 30
    assert resolve_test_timeout_s(None, get_platform("rocm")) == 300


def test_omitted_cli_test_timeout_follows_the_platform(tmp_path, monkeypatch):
    subgraphs = tmp_path / "subgraphs.json"
    subgraphs.write_text("[]")
    problem = tmp_path / "problem.py"
    problem.write_text("def model():\n    return 1\n")
    dispatch_seen: dict = {}
    pipeline_seen: dict = {}
    router_seen: dict = {}

    def fake_dispatch(*_args, **kwargs):
        dispatch_seen.update(kwargs)
        return tmp_path / "summary.json"

    def fake_pipeline(**kwargs):
        pipeline_seen.update(kwargs)
        return {}

    class FakeRouter:
        def __init__(self, **kwargs):
            router_seen.update(kwargs)

        def solve(self, _path):
            return SimpleNamespace(
                route="kernelagent", success=True, details={}, kernel_code=None
            )

    monkeypatch.setattr("Fuser.dispatch_kernel_agent.run", fake_dispatch)
    monkeypatch.setattr("Fuser.pipeline.run_pipeline", fake_pipeline)
    monkeypatch.setattr("Fuser.auto_agent.AutoKernelRouter", FakeRouter)
    from Fuser.auto_agent import main as auto_main
    from Fuser.dispatch_kernel_agent import main as dispatch_main
    from Fuser.pipeline import main as pipeline_main

    assert (
        dispatch_main(
            [
                "--subgraphs",
                str(subgraphs),
                "--out-dir",
                str(tmp_path / "out"),
                "--target-platform",
                "rocm",
            ]
        )
        == 0
    )
    assert pipeline_main(["--problem", str(problem), "--target-platform", "rocm"]) == 0
    assert auto_main(["--problem", str(problem), "--target-platform", "rocm"]) == 0
    for seen in (dispatch_seen, pipeline_seen, router_seen):
        assert seen["test_timeout_s"] is None
        assert resolve_test_timeout_s(seen["test_timeout_s"], "rocm") == 300
        assert resolve_test_timeout_s(seen["test_timeout_s"], "cuda") == 30
    assert pipeline_seen["run_timeout_s"] == 1200
    assert router_seen["run_timeout_s"] == 1200

    assert (
        dispatch_main(
            [
                "--subgraphs",
                str(subgraphs),
                "--out-dir",
                str(tmp_path / "out"),
                "--target-platform",
                "rocm",
                "--test-timeout-s",
                "30",
            ]
        )
        == 0
    )
    assert dispatch_seen["test_timeout_s"] == 30
    assert resolve_test_timeout_s(30, "rocm") == 30


def test_kernelagent_route_uses_the_test_timeout(monkeypatch):
    from Fuser.auto_agent import AutoKernelRouter

    seen: dict = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def generate_kernel(self, **_kwargs):
            return {
                "success": True,
                "kernel_code": "def kernel_function():\n    return 1\n",
            }

        def cleanup(self):
            return None

    monkeypatch.setattr("Fuser.auto_agent.TritonKernelAgent", FakeAgent)
    router = AutoKernelRouter.__new__(AutoKernelRouter)
    router.ka_num_workers = 1
    router.ka_max_rounds = 1
    router.ka_model = "m"
    router.ka_high_reasoning = False
    router.platform_config = get_platform("rocm")
    router.no_cusolver = False
    router.test_timeout_s = None
    router.run_timeout_s = 1200
    router._solve_with_kernelagent("problem")
    assert seen["test_timeout_s"] is None
    assert resolve_test_timeout_s(seen["test_timeout_s"], "rocm") == 300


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


@pytest.mark.parametrize(
    "device_id, expected",
    [
        ("0x738c", "AMD Instinct MI100"),
        ("0x7408", "AMD Instinct MI250X"),
        ("0x740c", "AMD Instinct MI250"),
        ("0x740f", "AMD Instinct MI210"),
        ("0x7410", "AMD Instinct MI210"),
        ("0x74a0", "AMD Instinct MI300A"),
        ("0x74a1", "AMD Instinct MI300X"),
        ("0x74a9", "AMD Instinct MI300X"),
        ("0x74a5", "AMD Instinct MI325X"),
        ("0x74b5", "AMD Instinct MI300X"),
        ("0x74b9", "AMD Instinct MI325X"),
        ("0x74bd", "AMD Instinct MI300X"),
        ("0x75a0", "AMD Instinct MI350X"),
        ("0x75a3", "AMD Instinct MI355X"),
        ("0x75b0", "AMD Instinct MI350X"),
        ("0x75b3", "AMD Instinct MI355X"),
    ],
)
def test_device_id_selects_an_existing_spec_row(monkeypatch, device_id, expected):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: f"GPU: 0\n    DEVICE_ID: {device_id}\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() == expected


def test_detect_amd_gpu_name_returns_none_without_asic_output(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: None)
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_returns_none_without_a_device_id(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    MARKET_NAME: AMD Instinct MI250X\n",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_none_when_hip_mask_selects_nothing(monkeypatch):
    from triton_kernel_agent.platform import rocm

    asic = "GPU: 0\n    DEVICE_ID: 0x74a1\n"
    listing = "GPU: 0\n    HIP_ID: 0\n"

    def run(args):
        if args == ["static", "--asic"]:
            return asic
        if args == ["list", "-e"]:
            return listing
        return None

    monkeypatch.setattr(rocm, "_run_amd_smi", run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert rocm.detect_amd_gpu_name() == "AMD Instinct MI300X"

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    assert rocm.detect_amd_gpu_name() is None


def test_detect_amd_gpu_name_propagates_unexpected_errors(monkeypatch):
    from triton_kernel_agent.platform import rocm

    def broken():
        raise RuntimeError("parser broke")

    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: "GPU: 0\n")
    monkeypatch.setattr(rocm, "_visible_hip_listing", broken)
    with pytest.raises(RuntimeError, match="parser broke"):
        rocm.detect_amd_gpu_name()


def test_unknown_device_id_asks_for_a_database_row(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    DEVICE_ID: 0x738e\n",
    )
    with pytest.raises(ValueError, match="0x738e") as exc:
        rocm.detect_amd_gpu_name()
    assert "gpu_specs_database.py" in str(exc.value)
    assert "_CHIP_ID_TO_SKU" in str(exc.value)


@pytest.mark.parametrize(
    "cu_count, expected",
    [
        (110, "AMD Instinct MI250X"),
        (104, "AMD Instinct MI250"),
        (None, "AMD Instinct MI250"),
    ],
)
def test_shared_device_id_is_resolved_by_cu_count(monkeypatch, cu_count, expected):
    from triton_kernel_agent.platform import rocm

    cu_line = f"        NUM_COMPUTE_UNITS: {cu_count}\n" if cu_count else ""
    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: f"GPU: 0\n    ASIC:\n        DEVICE_ID: 0x740c\n{cu_line}",
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    assert rocm.detect_amd_gpu_name() == expected


@pytest.mark.parametrize("device_id", ["0x74a2", "0x74b6"])
def test_shared_device_id_is_resolved_by_revision(monkeypatch, device_id):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, device_id, 304, rev_id="0xa1")
    assert rocm.detect_amd_gpu_name() == "AMD Instinct MI300X"


@pytest.mark.parametrize("rev_id", ["0x00", None])
@pytest.mark.parametrize("device_id", ["0x74a2", "0x74b6"])
def test_shared_device_id_without_the_mi300x_revision_is_not_guessed(
    monkeypatch, device_id, rev_id
):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, device_id, 80, rev_id=rev_id)
    with pytest.raises(ValueError, match=device_id) as exc:
        rocm.detect_amd_gpu_name()
    assert "_CHIP_AND_REVISION_TO_SKU" in str(exc.value)
    assert ("revision 0x00" in str(exc.value)) == (rev_id is not None)


def test_revision_is_read_for_the_visible_gpu():
    from triton_kernel_agent.platform import rocm

    listed = "GPU: 0\n    HIP_ID: 1\nGPU: 1\n    HIP_ID: 0\n"
    asic = (
        "GPU: 0\n    ASIC:\n        DEVICE_ID: 0x74a1\n        REV_ID: 0x00\n"
        "GPU: 1\n    ASIC:\n        DEVICE_ID: 0x74a2\n        REV_ID: 0xA1\n"
    )
    assert rocm._amd_smi_revision(listed, asic, 0) == 0xA1
    assert rocm._amd_smi_revision(listed, asic, 1) == 0x00
    no_revision = "GPU: 1\n    DEVICE_ID: 0x74a2\n"
    assert rocm._amd_smi_revision(listed, no_revision, 0) is None


def test_shared_id_vf_specs_follow_the_revision(monkeypatch):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x74a2", 152, rev_id="0xa1")
    full = get_gpu_specs("AMD Instinct MI300X")
    specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["cu_count"] == 152
    assert specs["peak_fp32_tflops"] == pytest.approx(
        full["peak_fp32_tflops"] * 0.5, abs=0.1
    )


@pytest.fixture(autouse=True)
def _clear_visible_cus_cache():
    from triton_kernel_agent.platform import rocm

    rocm._VISIBLE_GPU_CACHE.clear()
    yield
    rocm._VISIBLE_GPU_CACHE.clear()


def _mock_visible_gpu(
    monkeypatch, device_id, cu_count, vram_mb=None, bandwidth=None, rev_id=None
):
    from triton_kernel_agent.platform import rocm

    rev_line = f"        REV_ID: {rev_id}\n" if rev_id else ""
    asic = (
        f"GPU: 0\n    ASIC:\n        DEVICE_ID: {device_id}\n{rev_line}"
        f"        NUM_COMPUTE_UNITS: {cu_count}\n"
    )
    vram = (
        f"GPU: 0\n    VRAM:\n        SIZE: {vram_mb} MB\n"
        f"        MAX_BANDWIDTH: {bandwidth} GB/s\n"
        if vram_mb
        else ""
    )
    monkeypatch.setattr(
        rocm, "_run_amd_smi", lambda args: vram if "--vram" in args else asic
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )


@pytest.mark.parametrize(
    "device_id, name, cu_count, ratio",
    [
        ("0x75b0", "AMD Instinct MI350X", 128, 0.5),
        ("0x75b3", "AMD Instinct MI355X", 128, 0.5),
        ("0x75b0", "AMD Instinct MI350X", 32, 0.125),
        ("0x74b5", "AMD Instinct MI300X", 152, 0.5),
    ],
)
def test_vf_specs_are_scaled_to_the_visible_cus(
    monkeypatch, caplog, device_id, name, cu_count, ratio
):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, device_id, cu_count)
    full = get_gpu_specs(name)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["cu_count"] == specs["sm_count"] == cu_count
    for key in ("peak_fp32_tflops", "peak_fp64_tflops", "peak_fp16_tflops"):
        assert specs[key] == pytest.approx(full[key] * ratio, abs=0.1)
    assert specs["peak_memory_bw_gbps"] == full["peak_memory_bw_gbps"]
    assert f"{cu_count} compute units" in caplog.text
    assert f"the spec row has {full['cu_count']}" in caplog.text


def test_specs_are_unchanged_when_the_cu_count_matches(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75a3", 256)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI355X")
    assert "compute units" not in caplog.text


@pytest.mark.parametrize(
    "device_id, cu_count, name",
    [
        ("0x740c", 110, "AMD Instinct MI250X"),
        ("0x740c", 104, "AMD Instinct MI250"),
        ("0x75b0", 300, "AMD Instinct MI350X"),
    ],
)
def test_specs_are_never_scaled_up(monkeypatch, caplog, device_id, cu_count, name):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, device_id, cu_count)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs(name)
    assert "compute units" not in caplog.text


def test_partition_memory_with_full_reported_bandwidth_leaves_memory_sol_unmeasured(
    monkeypatch, caplog
):
    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import with_peak_specs
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b0", 128, vram_mb=147456, bandwidth=8000)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["memory_gb"] == 144
    assert specs["peak_memory_bw_gbps"] is None
    assert "memory SOL is not measured" in caplog.text
    assert "peak_memory_bw_gbps" not in with_peak_specs({}, specs)


def test_partition_uses_the_lower_bandwidth_amd_smi_reports(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b0", 128, vram_mb=147456, bandwidth=4000)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs["memory_gb"] == 144
    assert specs["peak_memory_bw_gbps"] == 4000
    assert "4000 GB/s peak memory bandwidth" in caplog.text


def test_full_device_memory_within_rounding_is_unchanged(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x74a1", 304, vram_mb=196592, bandwidth=5325)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs()

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert caplog.text == ""


def test_prompt_omits_bandwidth_when_it_is_unknown():
    from types import SimpleNamespace

    from jinja2 import Environment, FileSystemLoader

    specs = {**get_gpu_specs("AMD Instinct MI350X"), "peak_memory_bw_gbps": None}
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    env = Environment(loader=FileSystemLoader("triton_kernel_agent/templates"))
    prompt = env.get_template("kernel_optimization.j2").render(
        gpu_specs=specs,
        pytorch_baseline_ms=1.0,
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    assert "Peak Memory Bandwidth" not in prompt
    assert "- GPU: AMD Instinct MI350X" in prompt


def test_explicit_gpu_name_is_not_scaled_by_another_device(monkeypatch, caplog):
    from triton_kernel_agent.platform.rocm import ROCmAcceleratorSpecsProvider

    _mock_visible_gpu(monkeypatch, "0x75b3", 128)
    with caplog.at_level("WARNING"):
        specs = ROCmAcceleratorSpecsProvider().get_specs("AMD Instinct MI300X")

    assert specs == get_gpu_specs("AMD Instinct MI300X")
    assert "compute units" not in caplog.text


def test_specs_are_unchanged_without_a_cu_count(monkeypatch):
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm, "_run_amd_smi", lambda args: "GPU: 0\n    DEVICE_ID: 0x75b3\n"
    )
    monkeypatch.setattr(
        rocm, "_visible_hip_listing", lambda: ("GPU: 0\n    HIP_ID: 0\n", 0)
    )
    specs = get_gpu_specs("AMD Instinct MI350X")
    assert rocm.fit_specs_to_visible_gpu(specs) == specs


def test_scaling_probes_amd_smi_once_per_visibility_mask(monkeypatch):
    from triton_kernel_agent.platform import rocm

    _mock_visible_gpu(monkeypatch, "0x75b0", 128)
    calls = []
    real = rocm._visible_asic_or_none
    monkeypatch.setattr(
        rocm, "_visible_asic_or_none", lambda: calls.append(1) or real()
    )
    specs = get_gpu_specs("AMD Instinct MI350X")

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    for _ in range(3):
        assert rocm.fit_specs_to_visible_gpu(specs)["cu_count"] == 128
    assert len(calls) == 1

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    rocm.fit_specs_to_visible_gpu(specs)
    assert len(calls) == 2


def test_scaling_does_not_cache_a_missing_amd_smi(monkeypatch):
    from triton_kernel_agent.platform import rocm

    specs = get_gpu_specs("AMD Instinct MI350X")
    monkeypatch.setattr(rocm, "_run_amd_smi", lambda args: None)
    assert rocm.fit_specs_to_visible_gpu(specs) == specs

    _mock_visible_gpu(monkeypatch, "0x75b0", 128)
    assert rocm.fit_specs_to_visible_gpu(specs)["cu_count"] == 128


def test_prompt_uses_cu_labels():
    mi300a = get_gpu_specs("AMD Instinct MI300A")
    assert mi300a is not None
    text = _format_gpu_specs(mi300a)
    assert "CU Count" in text
    assert "SM Count" not in text
    assert "Peak FP32 Performance: 61.3" in text
    assert "HBM3 unified" in text

    h100 = get_gpu_specs("NVIDIA H100 SXM5 80GB")
    assert h100 is not None
    assert "packed" not in _format_gpu_specs(h100)

    mi350 = get_gpu_specs("AMD Instinct MI350X")
    assert mi350 is not None
    assert "Specs confidence" not in _format_gpu_specs(mi350)
    assert "- Peak FP32 Performance: 144" in _format_gpu_specs(mi350)
    assert "(packed)" not in _format_gpu_specs(mi350)


def _render_optimization_prompt(gpu_specs: dict) -> str:
    manager = PromptManager(target_platform=get_platform("rocm"))
    return manager.render_kernel_optimization_prompt(
        problem_description="problem",
        kernel_code="kernel",
        gpu_specs=gpu_specs,
        roofline={},
        category="memory",
        summary="summary",
        reasoning="reasoning",
        root_cause={"cause": "cause"},
        recommended_fix={"fix": "fix"},
        pytorch_baseline_ms=1.0,
        current_best_ms=1.0,
    )


def test_rocm_kernel_guidance_skips_sku_numbers():
    text = get_platform("rocm").kernel_guidance
    assert "MI300X" not in text
    assert "MI350X" not in text
    assert "wavefront size 64" in text
    assert "warp_size=32" in text
    assert "Do not use tensor descriptors or TMA" in text
    assert "Do not pass warp_specialize" in text
    assert (
        "Where this section conflicts with the Triton programming guidelines, "
        "follow this section."
    ) in text
    assert "fp8 is available on gfx942" in text
    assert "BF16 matrix units are available on CDNA" in text


def test_optimization_prompt_uses_cu_labels_for_cdna():
    mi300 = get_gpu_specs("AMD Instinct MI300X")
    assert mi300 is not None
    text = _render_optimization_prompt(mi300)
    assert "CU Count: 304" in text
    assert "Peak FP32: 81.7 TFLOPS" in text
    assert "(packed)" not in text
    mi350 = get_gpu_specs("AMD Instinct MI350X")
    assert mi350 is not None
    mi350_text = _render_optimization_prompt(mi350)
    assert "Peak FP32: 144.2 TFLOPS" in mi350_text
    assert "(packed)" not in mi350_text
    assert "Max Threads per CU" in text
    assert "L1 Cache per CU" in text
    assert "SM Count" not in text
    assert "Do not use tensor descriptors or TMA" in text
    assert "Do not pass warp_specialize" in text

    cuda = PromptManager(target_platform=get_platform("cuda"))
    cuda_text = cuda.render_kernel_optimization_prompt(
        problem_description="problem",
        kernel_code="kernel",
        gpu_specs=mi300,
        roofline={},
        category="memory",
        summary="summary",
        reasoning="reasoning",
        root_cause={"cause": "cause"},
        recommended_fix={"fix": "fix"},
        pytorch_baseline_ms=1.0,
        current_best_ms=1.0,
    )
    assert "tensor descriptors" not in cuda_text
    assert "warp_specialize" not in cuda_text

    h100 = get_gpu_specs("NVIDIA H100 SXM5 80GB")
    assert h100 is not None
    nvidia = _render_optimization_prompt(h100)
    assert "SM Count:" in nvidia
    assert "CU Count" not in nvidia
    assert "packed" not in nvidia.split("## PROBLEM")[0]


@pytest.mark.parametrize("peak", [0.0, None, "missing"])
def test_optimization_prompt_omits_unknown_fp32_peak(peak):
    mi300 = get_gpu_specs("AMD Instinct MI300X")
    assert mi300 is not None
    specs = {k: v for k, v in mi300.items() if k != "peak_fp32_tflops"}
    if peak != "missing":
        specs["peak_fp32_tflops"] = peak
    text = _render_optimization_prompt(specs)
    assert "Peak FP32" not in text
    assert "Peak FP16" in text


@pytest.mark.parametrize(
    "name, vector, packed",
    [
        ("AMD Instinct MI210", "22.6", "45.3"),
        ("AMD Instinct MI250X", "23.9", "47.9"),
    ],
)
def test_optimization_prompt_gives_packed_fp32_peak_on_gfx90a(name, vector, packed):
    specs = get_gpu_specs(name)
    assert specs is not None
    text = _render_optimization_prompt(specs)
    assert f"- Peak FP32: {vector} TFLOPS" in text
    assert f"- Peak FP32 (packed): {packed} TFLOPS" in text


@pytest.mark.parametrize(
    "name", ["AMD Instinct MI300X", "AMD Instinct MI300A", "AMD Instinct MI350X"]
)
def test_optimization_prompt_has_no_packed_fp32_peak_on_gfx942_gfx950(name):
    specs = get_gpu_specs(name)
    assert specs is not None
    assert "(packed)" not in _render_optimization_prompt(specs)


def test_judger_prompt_gives_packed_fp32_peak_on_gfx90a():
    from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
        _format_gpu_specs,
    )

    specs = get_gpu_specs("AMD Instinct MI250X")
    assert specs is not None
    text = _format_gpu_specs(specs)
    assert "- Peak FP32 Performance: 23.9" in text
    assert "- Peak FP32 Performance (packed): 47.9 TFLOPS" in text


def test_judger_prompt_has_no_packed_fp32_peak_on_mi300x():
    from kernel_perf_agent.kernel_opt.diagnose_prompt.judger_prompt import (
        _format_gpu_specs,
    )

    specs = get_gpu_specs("AMD Instinct MI300X")
    assert specs is not None
    text = _format_gpu_specs(specs)
    assert "- Peak FP32 Performance: 81.7" in text
    assert "(packed)" not in text


def test_refinement_prompt_includes_rocm_kernel_guidance():
    rocm = PromptManager(target_platform=get_platform("rocm"))
    text = rocm.render_kernel_refinement_prompt(
        problem_description="problem",
        test_code="test",
        kernel_code="kernel",
        error_info={"stderr": "", "stdout": ""},
    )
    assert "AMD ROCm-Specific Optimizations" in text
    assert "Do not pass warp_specialize" in text

    cuda = PromptManager(target_platform=get_platform("cuda"))
    cuda_text = cuda.render_kernel_refinement_prompt(
        problem_description="problem",
        test_code="test",
        kernel_code="kernel",
        error_info={"stderr": "", "stdout": ""},
    )
    assert "AMD ROCm-Specific Optimizations" not in cuda_text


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


def test_missing_rocprof_csv_is_not_a_profile(tmp_path):
    stats = tmp_path / "rocprof_round_1_stats.csv"
    pmc = tmp_path / "rocprof_round_1_pmc.csv"
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)

    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "kernel,1,2000000,2000000,100\n"
    )
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)


def test_collected_rocprof_csvs_keep_measured_counters(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "kernel,1,2000000,2000000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,kernel,0,2000000\n"
    )
    pmc.write_text(
        "KernelName,SQ_INSTS_VALU,SQ_INSTS_SALU,TCC_HIT_sum,TCC_MISS_sum\n"
        "kernel,900,100,80,20\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["duration_ms"] == 2.0
    assert metrics["sq_insts_valu"] == 900.0
    assert metrics["valu_utilization_pct"] == 90.0
    assert "compute_sol_pct" not in metrics
    assert "memory_sol_pct" not in metrics
    assert metrics["tcc_hit"] == 80.0
    assert metrics["tcc_miss"] == 20.0
    assert "sq_waves" not in metrics
    assert "tcc_ea_rdreq" not in metrics
    assert "fetch_size_kb" not in metrics


def test_duration_is_the_median_triton_dispatch(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,2,3000,1500,10\n"
        "triton_add,4,140000,35000,90\n"
        "_reduce_kernel,4,2000,500,1\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,at::native::fill,0,1000\n"
        "KERNEL_DISPATCH,triton_add,1000,21000\n"
        "KERNEL_DISPATCH,triton_add,21000,41000\n"
        "KERNEL_DISPATCH,triton_add,41000,61000\n"
        "KERNEL_DISPATCH,triton_add,61000,141000\n"
        "KERNEL_DISPATCH,_reduce_kernel,141000,141500\n"
        "KERNEL_DISPATCH,at::native::fill,141500,144000\n"
    )
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,100\n")
    metrics = _merge_rocprof_outputs(stats, pmc)
    # triton_add dispatches are 20000, 20000, 20000 and 80000 ns. The median
    # is 20000 ns. The slow last dispatch and the later _reduce_kernel are not.
    assert metrics["duration_ms"] == pytest.approx(0.02)


def test_busier_helper_kernel_is_the_profiled_dispatch(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    # Helper wins on TotalDurationNs only. Main has more calls and a shorter
    # average, and it is the later row.
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,1,3000,3000,0\n"
        "triton_helper,2,1000000,500000,56\n"
        "triton_main,8,800000,100000,44\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_helper,0,500000\n"
        "KERNEL_DISPATCH,triton_main,500000,600000\n"
        "KERNEL_DISPATCH,triton_helper,600000,1100000\n"
        "KERNEL_DISPATCH,triton_main,1100000,1200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,triton_helper,SQ_INSTS_VALU,10\n"
        "2,triton_main,SQ_INSTS_VALU,900\n"
        "3,triton_helper,SQ_INSTS_VALU,40\n"
        "4,triton_main,SQ_INSTS_VALU,800\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    # Median helper dispatch is 500000 ns. Median main dispatch is 100000 ns.
    assert metrics["duration_ms"] == pytest.approx(0.5)
    assert metrics["sq_insts_valu"] == 40.0


@pytest.mark.parametrize(
    "runtime_kernel", ["__amd_rocclr_copyBuffer", "void at::native::elementwise"]
)
def test_runtime_kernel_does_not_win_the_profiled_dispatch(tmp_path, runtime_kernel):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    # The runtime kernel has more total time than the Triton kernel.
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        f"{runtime_kernel},1,2000000,2000000,83\n"
        "triton_add,4,400000,100000,17\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        f"KERNEL_DISPATCH,{runtime_kernel},0,2000000\n"
        "KERNEL_DISPATCH,triton_add,2000000,2100000\n"
        "KERNEL_DISPATCH,triton_add,2100000,2200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        f"1,{runtime_kernel},SQ_INSTS_VALU,1\n"
        "2,triton_add,SQ_INSTS_VALU,10\n"
        "3,triton_add,SQ_INSTS_VALU,80\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    # Median triton_add is 100000 ns. The longer runtime kernel is not the duration.
    assert metrics["duration_ms"] == pytest.approx(0.1)
    assert metrics["sq_insts_valu"] == 80.0


def test_pmc_keeps_the_last_dispatch_of_the_profiled_kernel(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "at::native::vectorized_elementwise,1,3000,3000,1\n"
        "triton_kernel,2,200000,100000,99\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_kernel,0,100000\n"
        "KERNEL_DISPATCH,triton_kernel,100000,200000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,triton_kernel,SQ_INSTS_VALU,100\n"
        "2,triton_kernel,SQ_INSTS_VALU,250\n"
        "3,at::native::vectorized_elementwise,SQ_INSTS_VALU,900\n"
    )
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["sq_insts_valu"] == 250.0


def _merged_metrics(tmp_path, counters: dict[str, float]) -> dict:
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\ntriton_k,1,100000,100000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,triton_k,0,100000\n"
    )
    pmc.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        + "".join(f"1,triton_k,{name},{value}\n" for name, value in counters.items())
    )
    return _merge_rocprof_outputs(stats, pmc)


@pytest.mark.parametrize(
    "counters,flops",
    [
        pytest.param({"SQ_INSTS_VALU_FLOPS_FP32": 134217728}, 8589934592, id="gfx950"),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F32": 10,
                "SQ_INSTS_VALU_MUL_F32": 20,
                "SQ_INSTS_VALU_FMA_F32": 67108864,
            },
            64 * (10 + 20 + 2 * 67108864),
            id="gfx90a_gfx942",
        ),
    ],
)
def test_compute_counters_become_fp32_flops_and_mfma_util(tmp_path, counters, flops):
    metrics = _merged_metrics(tmp_path, {**counters, "MfmaUtil": 17.5})
    assert metrics["valu_fp32_flops"] == flops
    assert metrics["mfma_util_pct"] == 17.5


def test_missing_compute_counters_are_not_zero(tmp_path):
    metrics = _merged_metrics(
        tmp_path, {"SQ_INSTS_VALU_FMA_F32": 5, "SQ_INSTS_VALU": 9}
    )
    assert "valu_fp32_flops" not in metrics
    assert "mfma_util_pct" not in metrics


@pytest.mark.parametrize(
    "counters,key,flops",
    [
        pytest.param(
            {"SQ_INSTS_VALU_FLOPS_FP16": 100},
            "valu_fp16_flops",
            64 * 100,
            id="fp16-gfx950",
        ),
        pytest.param(
            {"SQ_INSTS_VALU_FLOPS_FP64": 100},
            "valu_fp64_flops",
            64 * 100,
            id="fp64-gfx950",
        ),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F16": 10,
                "SQ_INSTS_VALU_MUL_F16": 20,
                "SQ_INSTS_VALU_FMA_F16": 30,
            },
            "valu_fp16_flops",
            64 * (10 + 20 + 2 * 30),
            id="fp16-gfx90a_gfx942",
        ),
        pytest.param(
            {
                "SQ_INSTS_VALU_ADD_F64": 10,
                "SQ_INSTS_VALU_MUL_F64": 20,
                "SQ_INSTS_VALU_FMA_F64": 30,
            },
            "valu_fp64_flops",
            64 * (10 + 20 + 2 * 30),
            id="fp64-gfx90a_gfx942",
        ),
    ],
)
def test_fp16_and_fp64_counters_become_flops(tmp_path, counters, key, flops):
    assert _merged_metrics(tmp_path, counters)[key] == flops


def _run_pmc_passes_with_compute_script(
    tmp_path, compute_source: str, timeout: int = 30
):
    """Run every PMC pass with a fake rocprofv3.

    ``compute_source`` is the fake's body for the compute pass, which is the
    one that asks for MfmaUtil. It drops ``compute_pass_ran`` first.
    """
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "dest = out.with_name(out.name + '_counter_collection.csv')\n"
        "if 'MfmaUtil' in text:\n"
        "    (out.parent / 'compute_pass_ran').write_text('1')\n"
        + compute_source
        + "else:\n"
        "    dest.write_text('Counter_Name,Counter_Value\\nSQ_WAVES,1\\n')\n",
    )
    pmc = tmp_path / "pmc.csv"
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=timeout,
    )
    return Path(str(pmc) + "_counter_collection.csv")


@pytest.mark.parametrize(
    "compute_source",
    [
        pytest.param("    raise SystemExit(0)\n", id="exit-0-without-csv"),
        pytest.param("    raise SystemExit(1)\n", id="nonzero-exit"),
        pytest.param(
            "    dest.write_text('Counter_Name,Counter_Value\\n')\n", id="header-only"
        ),
    ],
)
def test_failed_compute_pass_does_not_fail_the_profile(tmp_path, compute_source):
    merged = _run_pmc_passes_with_compute_script(tmp_path, compute_source)
    assert (tmp_path / "compute_pass_ran").is_file()
    assert "SQ_WAVES,1" in merged.read_text()


def test_compute_pass_counters_reach_the_merged_csv(tmp_path):
    merged = _run_pmc_passes_with_compute_script(
        tmp_path, "    dest.write_text('Counter_Name,Counter_Value\\nMfmaUtil,3\\n')\n"
    )
    assert "MfmaUtil,3" in merged.read_text()


def test_compute_pass_timeout_is_not_skipped(tmp_path):
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _run_pmc_passes_with_compute_script(tmp_path, "    time.sleep(30)\n", timeout=1)
    assert (tmp_path / "compute_pass_ran").is_file()
    assert time.monotonic() - started < 15


@pytest.mark.parametrize(
    "counters,sol",
    [
        pytest.param({"valu_fp32_flops": 7.2e9, "mfma_util_pct": 5.0}, 50.0, id="valu"),
        pytest.param(
            {"valu_fp32_flops": 7.2e9, "mfma_util_pct": 80.0}, 80.0, id="mfma"
        ),
        pytest.param(
            {"valu_fp32_flops": 1e12, "mfma_util_pct": 0.0}, 100.0, id="clamp"
        ),
    ],
)
def test_compute_sol_is_the_busier_of_valu_flops_and_mfma(counters, sol):
    metrics = {"duration_ms": 1.0, "peak_fp32_tflops": 14.4, **counters}
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is True
    assert result.compute_sol_pct == pytest.approx(sol)
    assert result.efficiency_pct == pytest.approx(sol)


@pytest.mark.parametrize(
    "drop", ["valu_fp32_flops", "mfma_util_pct", "peak_fp32_tflops", "duration_ms"]
)
def test_compute_sol_needs_every_input(drop):
    metrics = {
        "valu_fp32_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
    }
    del metrics[drop]
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"mfma_util_pct": "n/a"}, id="mfma-text"),
        pytest.param({"duration_ms": "n/a"}, id="duration-text"),
        pytest.param({"duration_ms": 0.0}, id="duration-zero"),
    ],
)
def test_unusable_counter_values_leave_compute_sol_unmeasured(bad):
    metrics = {
        "valu_fp32_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
        **bad,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False


def test_fp64_valu_is_scored_against_the_fp64_peak():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp64_flops": 7.2e9,
        "mfma_util_pct": 0.0,
        "peak_fp64_tflops": 14.4,
        "peak_fp32_tflops": 144.2,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_pct == pytest.approx(50.0)


def test_fp16_valu_is_scored_against_the_fp16_peak():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp16_flops": 7.2e9,
        "mfma_util_pct": 0.0,
        "peak_fp16_vector_tflops": 14.4,
        "peak_fp32_tflops": 144.2,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_pct == pytest.approx(50.0)


@pytest.mark.parametrize(
    "gpu_name",
    [
        "AMD Instinct MI300X",
        "AMD Instinct MI300A",
        "AMD Instinct MI350X",
        "AMD Instinct MI250X",
        "AMD Instinct MI250",
        "AMD Instinct MI210",
    ],
)
def test_every_counter_capable_row_has_every_valu_peak(gpu_name):
    specs = get_gpu_specs(gpu_name)
    metrics = {
        "duration_ms": 1.0,
        "mfma_util_pct": 0.0,
        "valu_fp16_flops": 1e9,
        "valu_fp32_flops": 1e9,
        "valu_fp64_flops": 1e9,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=with_peak_specs(metrics, specs))
    assert result.compute_sol_measured is True


def test_fp16_valu_without_a_fp16_peak_is_not_measured():
    metrics = {
        "duration_ms": 1.0,
        "valu_fp16_flops": 7.2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 14.4,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


def test_with_peak_specs_copies_missing_peaks_and_keeps_measured_ones():
    specs = {"peak_memory_bw_gbps": 8000, "peak_fp32_tflops": 144.2}
    assert with_peak_specs({}, specs) == specs
    assert with_peak_specs({"peak_fp32_tflops": 1.0}, specs) == {
        "peak_memory_bw_gbps": 8000,
        "peak_fp32_tflops": 1.0,
    }
    assert with_peak_specs({"duration_ms": 1.0}, None) == {"duration_ms": 1.0}


def test_caller_supplied_compute_sol_beats_the_counters():
    metrics = {
        "compute_sol_pct": 12.0,
        "valu_fp32_flops": 1e12,
        "mfma_util_pct": 90.0,
        "peak_fp32_tflops": 14.4,
        "duration_ms": 1.0,
    }
    assert ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics).compute_sol_pct == 12.0


@pytest.mark.parametrize(
    "flops,fetch_kb,efficiency,bottleneck,at_roofline",
    [
        pytest.param(2e9, 585937.5, 60.0, "memory", False, id="memory-above-compute"),
        pytest.param(9e9, 585937.5, 90.0, "compute", True, id="compute-at-roofline"),
        pytest.param(2e9, None, 20.0, "compute", False, id="memory-unmeasured"),
    ],
)
def test_counter_compute_sol_sets_efficiency_and_bottleneck(
    flops, fetch_kb, efficiency, bottleneck, at_roofline
):
    metrics = {
        "valu_fp32_flops": flops,
        "mfma_util_pct": 0.0,
        "peak_fp32_tflops": 10.0,
        "duration_ms": 1.0,
    }
    if fetch_kb is not None:
        metrics.update({"fetch_size_kb": fetch_kb, "peak_memory_bw_gbps": 1000})
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.efficiency_pct == pytest.approx(efficiency)
    assert result.bottleneck == bottleneck
    assert result.at_roofline is at_roofline


@pytest.mark.parametrize("zero", ["duration_ms", "peak_fp32_tflops"])
def test_zero_duration_or_peak_leaves_compute_sol_unmeasured(zero):
    metrics = {
        "valu_fp32_flops": 2e9,
        "mfma_util_pct": 5.0,
        "peak_fp32_tflops": 10.0,
        "duration_ms": 1.0,
        zero: 0.0,
    }
    result = ROCmRooflineAnalyzer().analyze(ncu_metrics=metrics)
    assert result.compute_sol_measured is False
    assert result.bottleneck == "unknown"


def test_l2_hit_rate_and_vmem_share_come_from_counters(tmp_path):
    metrics = _merged_metrics(
        tmp_path,
        {
            "TCC_HIT_sum": 8,
            "TCC_MISS_sum": 2,
            "SQ_INSTS_VALU": 60,
            "SQ_INSTS_VMEM_RD": 30,
            "SQ_INSTS_VMEM_WR": 10,
        },
    )
    assert metrics["tcc_cache_hit_rate_pct"] == pytest.approx(80.0)
    assert metrics["valu_utilization_pct"] == pytest.approx(60.0)
    assert metrics["memory_bound_pct"] == pytest.approx(40.0)
    idle = _merged_metrics(tmp_path, {"TCC_HIT_sum": 0, "TCC_MISS_sum": 0})
    assert idle["tcc_cache_hit_rate_pct"] == 0.0


def test_gfx942_ea_names_fill_the_ea_metrics(tmp_path):
    metrics = _merged_metrics(
        tmp_path, {"TCC_EA0_RDREQ_sum": 11, "TCC_EA0_WRREQ_sum": 7}
    )
    assert metrics["tcc_ea_rdreq"] == 11.0
    assert metrics["tcc_ea_wrreq"] == 7.0


def test_gfx950_flops_counter_wins_over_instruction_counts(tmp_path):
    metrics = _merged_metrics(
        tmp_path,
        {
            "SQ_INSTS_VALU_FLOPS_FP32": 100,
            "SQ_INSTS_VALU_ADD_F32": 1,
            "SQ_INSTS_VALU_MUL_F32": 1,
            "SQ_INSTS_VALU_FMA_F32": 1,
        },
    )
    assert metrics["valu_fp32_flops"] == 6400


def test_stats_csv_without_kernel_trace_is_not_a_profile(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "triton_add,4,204960,51240,100\n"
    )
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,100\n")
    with pytest.raises(RuntimeError, match="kernel trace has no dispatch"):
        _merge_rocprof_outputs(stats, pmc)


def test_stats_csv_without_averagens_is_not_a_profile(tmp_path):
    stats = tmp_path / "stats.csv"
    pmc = tmp_path / "pmc.csv"
    stats.write_text("Name,Calls,Duration(ns)\nkernel,1,2000000\n")
    pmc.write_text("Counter_Name,Counter_Value\nSQ_INSTS_VALU,900\nSQ_INSTS_SALU,100\n")
    with pytest.raises(RuntimeError, match="no AverageNs"):
        _merge_rocprof_outputs(stats, pmc)


def _fake_rocprof(path, source: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + source)
    path.chmod(0o755)
    return str(path)


def test_rocprofv3_pass_without_csv_is_not_collected(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "if out.endswith('_pass0_0'):\n"
        "    open(out + '_counter_collection.csv', 'w').write(\n"
        "        'Counter_Name,Counter_Value\\nSQ_INSTS_VALU,900\\n'\n"
        "    )\n",
    )
    out_csv = tmp_path / "pmc.csv"
    with pytest.raises(RuntimeError, match="wrote no"):
        _run_rocprofv3_pmc_passes(
            rocprof_bin=bin_path,
            benchmark_script=tmp_path / "bench.py",
            workdir=tmp_path,
            out_csv=out_csv,
            python_executable=sys.executable,
            env={},
            timeout=30,
        )
    assert not Path(str(out_csv) + "_counter_collection.csv").exists()


def test_rocprof_exit_0_does_not_keep_the_previous_kernel(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3", "import sys\nraise SystemExit(0)\n"
    )
    stats = tmp_path / "rocprof_round_1_stats.csv"
    pmc = tmp_path / "rocprof_round_1_pmc.csv"
    stats.with_name(stats.name + "_kernel_stats.csv").write_text(
        "Name,Calls,TotalDurationNs,AverageNs,Percentage\n"
        "old_kernel,1,5000000,5000000,100\n"
    )
    Path(str(stats) + "_kernel_trace.csv").write_text(
        "Kind,Kernel_Name,Start_Timestamp,End_Timestamp\n"
        "KERNEL_DISPATCH,old_kernel,0,5000000\n"
    )
    # Pass 2 choice 0 is TCC_EA0_RDREQ. Pass 4 is FETCH_SIZE.
    Path(str(pmc) + "_pass2_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nTCC_EA0_RDREQ_sum,99\n"
    )
    Path(str(pmc) + "_pass4_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nFETCH_SIZE,4194304\n"
    )
    shared = {
        "rocprof_bin": bin_path,
        "benchmark_script": tmp_path / "bench.py",
        "workdir": tmp_path,
        "python_executable": sys.executable,
        "env": {},
        "timeout": 30,
    }
    with pytest.raises(RuntimeError, match="did not write"):
        _run_rocprof_stats(out_csv=stats, **shared)
    with pytest.raises(RuntimeError, match="wrote no"):
        _run_rocprofv3_pmc_passes(out_csv=pmc, **shared)
    with pytest.raises(RuntimeError, match="without a usable CSV"):
        _merge_rocprof_outputs(stats, pmc)


def test_rocprof_stale_ea_file_does_not_skip_the_backup_name(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "if 'TCC_EA0_' in text:\n"
        "    raise SystemExit(0)\n"
        "name, value = 'SQ_WAVES', '1'\n"
        "if 'TCC_EA_RDREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "elif 'TCC_EA_WRREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "elif 'FETCH_SIZE' in text:\n"
        "    name, value = 'FETCH_SIZE', '8'\n"
        "out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "    f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        ")\n",
    )
    pmc = tmp_path / "pmc.csv"
    Path(str(pmc) + "_pass2_0_counter_collection.csv").write_text(
        "Counter_Name,Counter_Value\nTCC_EA0_RDREQ_sum,99\n"
    )
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=30,
    )
    text = Path(str(pmc) + "_counter_collection.csv").read_text()
    assert "TCC_EA_RDREQ_sum,11" in text
    assert "TCC_EA0_RDREQ_sum,99" not in text
    assert "FETCH_SIZE,8" in text


def test_hung_rocprof_command_stops_at_the_profile_budget(tmp_path):
    script = tmp_path / "bench.py"
    script.write_text("print('hi')\n")
    bin_path = _fake_rocprof(tmp_path / "rocprofv3", "import time\ntime.sleep(30)\n")
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        profile_triton_kernel_rocm(
            benchmark_script=script,
            workdir=tmp_path,
            rocprof_bin=bin_path,
            timeout=1,
        )
    assert time.monotonic() - started < 10
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_profile_budget_is_shared_by_every_rocprof_command(tmp_path, monkeypatch):
    script = tmp_path / "bench.py"
    script.write_text("print('hi')\n")
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "if '--stats' not in args:\n"
        "    raise SystemExit(0)\n"
        "out.with_name(out.name + '_kernel_stats.csv').write_text(\n"
        "    'Name,Calls,TotalDurationNs,AverageNs,Percentage\\n'\n"
        "    'gemm,1,100000,100000,100\\n'\n"
        ")\n"
        "out.with_name(out.name + '_kernel_trace.csv').write_text(\n"
        "    'Kind,Kernel_Name,Start_Timestamp,End_Timestamp\\n'\n"
        "    'KERNEL_DISPATCH,gemm,0,100000\\n'\n"
        ")\n",
    )
    reads = {"n": 0}

    def monotonic():
        reads["n"] += 1
        # Deadline, then the stats command. The counter passes see a spent budget.
        if reads["n"] <= 2:
            return 1_000.0
        return 2_000.0

    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocprof_profiler.time.monotonic",
        monotonic,
    )
    with pytest.raises(subprocess.TimeoutExpired):
        profile_triton_kernel_rocm(
            benchmark_script=script,
            workdir=tmp_path,
            rocprof_bin=bin_path,
            timeout=600,
        )
    assert (tmp_path / "rocprof_output_stats.csv_kernel_stats.csv").is_file()
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_counter_pass_does_not_start_after_the_budget(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3", "import sys\nraise SystemExit(0)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_rocprofv3_pmc_passes(
            rocprof_bin=bin_path,
            benchmark_script=tmp_path / "bench.py",
            workdir=tmp_path,
            out_csv=tmp_path / "pmc.csv",
            python_executable=sys.executable,
            env={},
            timeout=30,
            deadline=time.monotonic() - 1,
        )
    assert not (tmp_path / "rocprof_input_pass0_0.txt").exists()


def test_rocprof_timeout_is_not_retried(tmp_path, monkeypatch):
    import logging

    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    calls = {"n": 0}

    def boom(**_kwargs):
        calls["n"] += 1
        raise subprocess.TimeoutExpired("rocprofv3", 600)

    monkeypatch.setattr(
        "triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler.profile_triton_kernel_rocm",
        boom,
    )
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("rocprof-timeout"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
        rocprof_bin_path="/fake/rocprofv3",
    )
    result = profiler._profile_kernel_impl(
        wrapper_file=tmp_path / "wrap.py",
        kernel_file=tmp_path / "kernel.py",
        problem_file=tmp_path / "problem.py",
        round_num=1,
        max_retries=2,
    )
    assert result is None
    assert calls["n"] == 1


def test_rocprofv3_uses_long_output_format(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if '-f' in args or '--output-format' not in args:\n"
        "    raise SystemExit(2)\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "if '--stats' in args:\n"
        "    out.with_name(out.name + '_kernel_stats.csv').write_text(\n"
        "        'Name,Calls,TotalDurationNs,AverageNs,Percentage\\n'\n"
        "        'gemm,1,100000,100000,100\\n'\n"
        "    )\n"
        "    out.with_name(out.name + '_kernel_trace.csv').write_text(\n"
        "        'Kind,Kernel_Name,Start_Timestamp,End_Timestamp\\n'\n"
        "        'KERNEL_DISPATCH,gemm,0,100000\\n'\n"
        "    )\n"
        "elif '-i' in args:\n"
        "    text = Path(args[args.index('-i') + 1]).read_text()\n"
        "    if 'TCC_EA0_' in text:\n"
        "        raise SystemExit(0)\n"
        "    name = text.split()[1]\n"
        "    value = '4' if name == 'SQ_WAVES' else '1'\n"
        "    if 'TCC_EA_RDREQ_sum' in text:\n"
        "        name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "    elif 'TCC_EA_WRREQ_sum' in text:\n"
        "        name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "    out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "        f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        "    )\n"
        "else:\n"
        "    raise SystemExit(2)\n",
    )
    stats = tmp_path / "rocprof_v3_stats.csv"
    pmc = tmp_path / "rocprof_v3_pmc.csv"
    shared = {
        "rocprof_bin": bin_path,
        "benchmark_script": tmp_path / "bench.py",
        "workdir": tmp_path,
        "python_executable": sys.executable,
        "env": {},
        "timeout": 30,
    }
    _run_rocprof_stats(out_csv=stats, **shared)
    _run_rocprof_pmc(out_csv=pmc, **shared)
    metrics = _merge_rocprof_outputs(stats, pmc)
    assert metrics["duration_ms"] == pytest.approx(0.1)
    # The gfx942 EA names write nothing, so the gfx90a names are collected
    # instead.
    assert metrics["sq_waves"] == 4.0
    assert metrics["tcc_ea_rdreq"] == 11.0
    assert metrics["tcc_ea_wrreq"] == 7.0


def test_rocprofv3_retries_ea_counter_after_nonzero_exit(tmp_path):
    bin_path = _fake_rocprof(
        tmp_path / "rocprofv3",
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out = Path(args[args.index('-o') + 1])\n"
        "text = Path(args[args.index('-i') + 1]).read_text()\n"
        "if 'TCC_EA0_' in text:\n"
        "    raise SystemExit(1)\n"
        "name, value = 'SQ_WAVES', '1'\n"
        "if 'TCC_EA_RDREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_RDREQ_sum', '11'\n"
        "elif 'TCC_EA_WRREQ_sum' in text:\n"
        "    name, value = 'TCC_EA_WRREQ_sum', '7'\n"
        "out.with_name(out.name + '_counter_collection.csv').write_text(\n"
        "    f'Counter_Name,Counter_Value\\n{name},{value}\\n'\n"
        ")\n",
    )
    pmc = tmp_path / "pmc.csv"
    _run_rocprofv3_pmc_passes(
        rocprof_bin=bin_path,
        benchmark_script=tmp_path / "bench.py",
        workdir=tmp_path,
        out_csv=pmc,
        python_executable=sys.executable,
        env={},
        timeout=30,
    )
    assert (tmp_path / "rocprof_input_pass2_1.txt").read_text() == (
        "pmc: TCC_EA_RDREQ_sum\n"
    )
    assert (tmp_path / "rocprof_input_pass3_1.txt").read_text() == (
        "pmc: TCC_EA_WRREQ_sum\n"
    )


def test_roofline_wrappers_expose_early_stop():
    wrapper = ROCmRooflineAnalyzerWrapper()
    result = wrapper.analyze(ncu_metrics=_FLAT_ROCM_METRICS)
    assert wrapper.config.early_stop is False
    stop = False
    for _ in range(wrapper.config.convergence_rounds):
        stop, _reason = wrapper.should_stop(result)
    assert stop is True
    assert NvidiaRooflineAnalyzer().config.early_stop is True


def _hide_rocm_masks(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)


def test_find_amd_smi_beside_python_before_resolved_path(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.rocm import _find_amd_smi

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    sibling = link_dir / "amd-smi"
    sibling.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/amd-smi",
    )
    monkeypatch.setattr("kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python))
    assert _find_amd_smi() == str(sibling)


def test_find_amd_smi_path_beats_resolved_python(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.rocm import _find_amd_smi

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    (real_dir / "amd-smi").write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/amd-smi",
    )
    monkeypatch.setattr("kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python))
    assert _find_amd_smi() == "/usr/bin/amd-smi"


def test_find_amd_smi_resolved_python_when_no_path(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.rocm import _find_amd_smi

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    resolved = real_dir / "amd-smi"
    resolved.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which", lambda _name: None
    )
    monkeypatch.setattr("kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python))
    assert _find_amd_smi() == str(resolved)


def test_amd_smi_path_beats_opt_rocm_when_no_sibling(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.rocm import _find_amd_smi

    python = tmp_path / "python"
    python.write_text("")
    bundled = Path("/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda name: "/usr/bin/amd-smi" if name == "amd-smi" else None,
    )
    monkeypatch.setattr("kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python))
    real_is_file = Path.is_file

    def is_file(self):
        if self == bundled:
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert _find_amd_smi() == "/usr/bin/amd-smi"


def test_find_amd_smi_uses_opt_rocm_bin(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.rocm import _find_amd_smi

    python = tmp_path / "python"
    python.write_text("")
    bundled = Path("/opt/rocm/bin/amd-smi")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which", lambda _name: None
    )
    monkeypatch.setattr("kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable", str(python))
    real_is_file = Path.is_file

    def is_file(self):
        if self == bundled:
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert _find_amd_smi() == str(bundled)


def test_hip_visible_devices_is_ignored_with_a_warning_without_amd(monkeypatch, caplog):
    import logging

    from triton_kernel_agent.opt_manager import _detect_gpus

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        return None

    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    with caplog.at_level(logging.WARNING, logger="triton_kernel_agent.opt_manager"):
        assert _detect_gpus() == [0, 1]
    assert "HIP_VISIBLE_DEVICES=1 is ignored" in caplog.text

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert _detect_gpus() == [0]


def test_config_must_name_the_detected_vendor(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import (
        OptimizationManager,
        _check_config_matches_vendor,
    )

    _check_config_matches_vendor("rocm", {"target_platform": "rocm"})
    _check_config_matches_vendor("rocm", {})
    _check_config_matches_vendor(
        "nvidia", {"target_platform": "cuda", "gpu_name": "NVIDIA H100 NVL 94GB"}
    )
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        _check_config_matches_vendor("rocm", {"target_platform": "cuda"})
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        _check_config_matches_vendor("rocm", {"gpu_name": "NVIDIA H100 NVL 94GB"})
    with pytest.raises(RuntimeError, match="Detected nvidia GPUs"):
        _check_config_matches_vendor("nvidia", {"gpu_name": "AMD Instinct MI300X"})

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("rocm", [0]),
    )
    greedy = Path(__file__).resolve().parents[1] / "examples/configs/greedy.yaml"
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        OptimizationManager(config=greedy, log_dir=tmp_path / "greedy-on-amd")
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        OptimizationManager(
            config=greedy, gpu_ids=[0], log_dir=tmp_path / "greedy-explicit-ids"
        )


def test_explicit_gpu_ids_still_check_the_requested_platform(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    def manager(platform, log_dir):
        return OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform=platform,
            gpu_ids=[0],
            log_dir=log_dir,
        )

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("nvidia", [0, 1]),
    )
    with pytest.raises(
        RuntimeError,
        match="ROCm platform was requested but NVIDIA devices were selected",
    ):
        manager("rocm", tmp_path / "rocm-on-nvidia")

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("rocm", [0]),
    )
    with pytest.raises(
        RuntimeError,
        match="NVIDIA platform was requested but ROCm devices were selected",
    ):
        manager("nvidia", tmp_path / "nvidia-on-rocm")
    assert manager("rocm", tmp_path / "rocm-on-rocm").gpu_ids == [0]

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: ("nvidia", []),
    )
    assert manager("rocm", tmp_path / "rocm-nothing-listed").gpu_ids == [0]

    def no_detection(requested=None):
        raise AssertionError("a dry run must not detect GPUs")

    monkeypatch.setattr("triton_kernel_agent.opt_manager._select_gpus", no_detection)
    assert manager("noop", tmp_path / "noop-explicit").gpu_ids == [0]


@pytest.mark.parametrize(
    "vendor, target_platform, hides_cuda_mask",
    [("rocm", "rocm", True), ("nvidia", "cuda", False)],
)
def test_explicit_gpu_ids_use_the_detected_vendor(
    monkeypatch, tmp_path, vendor, target_platform, hides_cuda_mask
):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._select_gpus",
        lambda requested=None: (vendor, [0, 1]),
    )
    manager = OptimizationManager(
        strategy="greedy", num_workers=1, gpu_ids=[1], log_dir=tmp_path / vendor
    )

    assert manager.gpu_ids == [1]
    assert manager.worker_kwargs["target_platform"] == target_platform
    assert manager._hide_caller_cuda_mask is hides_cuda_mask


def test_amd_strategy_config_omits_gpu_name():
    from omegaconf import OmegaConf

    config = Path(__file__).resolve().parents[1] / "examples/configs/amd.yaml"
    cfg = OmegaConf.load(config)
    assert cfg.get("gpu_name") in (None, "")


def test_rocprof_beside_symlink_beats_resolved_and_path(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    sibling = link_dir / "rocprofv3"
    sibling.write_text("")
    (real_dir / "rocprofv3").write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/rocprofv3",
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    assert _find_rocprof() == str(sibling)


def test_rocprof_path_beats_resolved_python(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    (real_dir / "rocprofv3").write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/rocprofv3",
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    assert _find_rocprof() == "/usr/bin/rocprofv3"


def test_rocprof_resolved_python_when_no_path(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    link_dir = tmp_path / "venv" / "bin"
    real_dir = tmp_path / "real"
    link_dir.mkdir(parents=True)
    real_dir.mkdir()
    real_python = real_dir / "python3"
    real_python.write_text("")
    python = link_dir / "python"
    python.symlink_to(real_python)
    resolved = real_dir / "rocprofv3"
    resolved.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    assert _find_rocprof() == str(resolved)


def test_rocprof_path_is_used_when_no_sibling(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    python = tmp_path / "python"
    python.write_text("")
    bundled = Path("/opt/rocm/bin/rocprofv3")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda name: "/usr/bin/rocprofv3" if name == "rocprofv3" else None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    real_is_file = Path.is_file

    def is_file(self):
        if self == bundled:
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert _find_rocprof() == "/usr/bin/rocprofv3"


def test_rocprof_old_opt_rocm_bin_is_last_resort(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    python = tmp_path / "python"
    python.write_text("")
    bundled = Path("/opt/rocm/bin/rocprofv3")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    real_is_file = Path.is_file

    def is_file(self):
        if self == bundled:
            return True
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert _find_rocprof() == str(bundled)


def test_rocprof_missing_raises(monkeypatch, tmp_path):
    from kernel_perf_agent.kernel_opt.profiler.rocprof_profiler import _find_rocprof

    python = tmp_path / "python"
    python.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: None,
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    with pytest.raises(FileNotFoundError, match="rocprofv3 not found"):
        _find_rocprof()


def test_profiler_uses_the_rocprof_beside_python(monkeypatch, tmp_path):
    import logging

    from triton_kernel_agent.opt_worker_component.profiling.rocm_kernel_profiler import (
        ROCmKernelProfiler,
    )

    link_dir = tmp_path / "venv" / "bin"
    link_dir.mkdir(parents=True)
    python = link_dir / "python"
    python.write_text("")
    sibling = link_dir / "rocprofv3"
    sibling.write_text("")
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.shutil.which",
        lambda _name: "/usr/bin/rocprofv3",
    )
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(python),
    )
    profiler = ROCmKernelProfiler(
        logger=logging.getLogger("test-rocprof"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
    )
    assert profiler.rocprof_bin == str(sibling)
    explicit = ROCmKernelProfiler(
        logger=logging.getLogger("test-rocprof"),
        artifacts_dir=tmp_path,
        logs_dir=tmp_path,
        rocprof_bin_path="/custom/bin/rocprofv3",
    )
    assert explicit.rocprof_bin == "/custom/bin/rocprofv3"


def test_mixed_node_uses_nvidia_unless_hip_visible_devices(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    launched: list[str] = []

    def query(argv):
        launched.append(argv[0])
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        if argv == ["amd-smi", "list", "-e"]:
            return (
                "GPU: 0\n    HIP_ID: 1\n"
                "GPU: 1\n    HIP_ID: 2\n"
                "GPU: 2\n    HIP_ID: 3\n"
                "GPU: 3\n    HIP_ID: 4\n"
            )
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)

    def use(cuda=None, hip=None, rocr=None):
        for name, value in (
            ("CUDA_VISIBLE_DEVICES", cuda),
            ("HIP_VISIBLE_DEVICES", hip),
            ("ROCR_VISIBLE_DEVICES", rocr),
        ):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        launched.clear()

    # No visibility variables: NVIDIA is the default.
    use()
    assert _detect_gpus() == [0, 1]
    assert launched == ["nvidia-smi"]

    # Only CUDA_VISIBLE_DEVICES is set, so its indexes are used.
    use(cuda="3")
    assert _detect_gpus() == [3]

    # HIP id 4 is listed, so AMD is selected.
    use(hip="4")
    assert _detect_gpus() == [4]
    assert "amd-smi" in launched

    # 9 is not a listed HIP id. amd-smi must run to see that, and the run
    # stays on ROCm with nothing visible instead of using NVIDIA.
    use(hip="9")
    assert _detect_gpus() == []
    assert launched == ["nvidia-smi", "amd-smi"]

    # An empty HIP variable disables AMD.
    use(hip="")
    assert _detect_gpus() == [0, 1]
    assert launched == ["nvidia-smi"]

    # Empty HIP disables AMD. The CUDA list supplies the NVIDIA id.
    use(cuda="0", hip="")
    assert _detect_gpus() == [0]

    # Empty CUDA disables NVIDIA, so a listed HIP id selects AMD.
    use(cuda="", hip="4")
    assert _detect_gpus() == [4]

    # Empty CUDA disables NVIDIA. HIP index 2 is the third ROCR device.
    use(cuda="", rocr="1,2,3", hip="2")
    assert _detect_gpus() == [3]

    # A CUDA list and a HIP list both name devices.
    use(cuda="0", hip="4")
    with pytest.raises(RuntimeError, match="conflicts"):
        _detect_gpus()


def test_path_binaries_use_nvidia_unless_hip_visible_devices(monkeypatch, tmp_path):
    """Run fake ``nvidia-smi`` and ``amd-smi`` from ``PATH``.

    The NVIDIA listing is the live output of
    ``nvidia-smi --query-gpu=index --format=csv,noheader`` on
    rocm-framework-h100-pcie.amd.com (two NVIDIA H100 PCIe GPUs). That host
    has no ``amd-smi``, so the HIP listing is synthetic and distinct.
    """
    from triton_kernel_agent.opt_manager import _detect_gpus

    bindir = tmp_path / "bin"
    bindir.mkdir()
    # Shebang is this test's interpreter. PATH below contains only bindir, so
    # ``#!/usr/bin/env python3`` cannot find Python. A bash wrapper is also
    # unsafe: the NVIDIA container sets BASH_ENV to a file that runs
    # ``nvidia-smi -q -d COMPUTE`` for every bash script, and a script of
    # that name then calls itself.
    shebang = f"#!{sys.executable}\n"
    nvidia = bindir / "nvidia-smi"
    nvidia.write_text(
        shebang
        + "import sys\n"
        + "if sys.argv[1:] == ['--query-gpu=index', '--format=csv,noheader']:\n"
        + "    sys.stdout.write('0\\n1\\n')\n"
        + "    raise SystemExit(0)\n"
        + "raise SystemExit(2)\n"
    )
    amd = bindir / "amd-smi"
    amd.write_text(
        shebang
        + "import sys\n"
        + "if sys.argv[1:] == ['list', '-e']:\n"
        + "    sys.stdout.write("
        + "'GPU: 0\\n    HIP_ID: 0\\n"
        + "GPU: 1\\n    HIP_ID: 1\\n"
        + "GPU: 2\\n    HIP_ID: 2\\n')\n"
        + "    raise SystemExit(0)\n"
        + "raise SystemExit(2)\n"
    )
    nvidia.chmod(0o755)
    amd.chmod(0o755)
    # Lookup checks beside this Python before PATH. Point it at a directory
    # with no sibling so the fakes above are the binaries under test.
    monkeypatch.setattr(
        "kernel_perf_agent.kernel_opt.profiler.rocm_tools.sys.executable",
        str(tmp_path / "python"),
    )
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)

    assert _detect_gpus() == [0, 1]
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2")
    assert _detect_gpus() == [2]


def test_no_listed_gpu_stops(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)
    with pytest.raises(RuntimeError, match="no GPU visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            log_dir=tmp_path / "no-gpu",
        )


def test_cuda_visible_devices_is_the_list_when_no_smi(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus, _nvidia_gpu_ids

    launched: list[str] = []

    def query(argv):
        launched.append(argv[0])

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _nvidia_gpu_ids() == ([0, 1], False)
    assert launched == []
    assert _detect_gpus() == [0, 1]
    assert launched == []


def test_cuda_visible_devices_is_a_hip_mask_when_nvidia_smi_is_missing(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    binary = "amd-smi"

    def query(argv):
        if argv == [binary, "list", "-e"]:
            return _amd_enum(2, 3, 0, 1)
        return None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _detect_gpus() == [0, 1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _detect_gpus() == []


def _amd_enum(*hip_ids: int) -> str:
    lines = []
    for index, hip_id in enumerate(hip_ids):
        lines.append(f"GPU: {index}\n    HIP_ID: {hip_id}\n")
    return "".join(lines)


def test_amd_smi_print_order_is_kept_when_nvidia_is_absent(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    binary = "amd-smi"
    enumerated = _amd_enum(2, 0, 1)

    def query(argv):
        if argv == [binary, "list", "-e"]:
            return enumerated
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    assert _detect_gpus() == [2, 0, 1]


def test_unmatched_hip_visible_devices_disables_amd(monkeypatch):
    from triton_kernel_agent.opt_manager import _detect_gpus

    binary = "amd-smi"

    def amd_only(argv):
        if argv == [binary, "list", "-e"]:
            return _amd_enum(0)
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: binary
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", amd_only)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    assert _detect_gpus() == []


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

    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import ROCmRooflineAnalyzer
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

    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import ROCmRooflineAnalyzer
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform import rocm

    monkeypatch.setattr(
        rocm,
        "_run_amd_smi",
        lambda args: "GPU: 0\n    DEVICE_ID: 0x74b6\n",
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
    with pytest.raises(ValueError, match="0x74b6"):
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


def test_visible_hip_id_uses_the_detected_list(monkeypatch):
    from triton_kernel_agent.platform.rocm import _visible_hip_listing

    def visible_hip_id() -> int:
        return _visible_hip_listing()[1]

    listing = "GPU: 0\n    HIP_ID: 2\nGPU: 1\n    HIP_ID: 0\nGPU: 2\n    HIP_ID: 1\n"

    def run(args):
        if args == ["list", "-e"]:
            return listing
        return None

    monkeypatch.setattr("triton_kernel_agent.platform.rocm._run_amd_smi", run)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert visible_hip_id() == 2

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(RuntimeError, match="no GPU visible"):
        visible_hip_id()

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._run_amd_smi", lambda _args: None
    )
    with pytest.raises(RuntimeError, match="no GPU visible"):
        visible_hip_id()


def test_chip_lookup_uses_the_listing_that_produced_the_hip_id(monkeypatch):
    from triton_kernel_agent.platform.rocm import _amd_smi_device_id, _visible_asic

    listed = "GPU: 0\n    HIP_ID: 2\nGPU: 1\n    HIP_ID: 0\n"
    asic = "GPU: 0\n    DEVICE_ID: 0x7408\nGPU: 1\n    DEVICE_ID: 0x740c\n"

    def run(args):
        if args == ["list", "-e"]:
            return None
        if args == ["list"]:
            return listed
        if args == ["static", "--asic"]:
            return asic
        return None

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._run_amd_smi", run)
    # HIP id 2 is GPU 0. Using 2 as an ASIC index would miss both records.
    asic_text, listed_text, hip_id = _visible_asic()
    assert hip_id == 2
    assert _amd_smi_device_id(listed_text, asic_text, hip_id) == 0x7408
    assert _amd_smi_device_id(listed_text, asic_text, 0) == 0x740C


def test_manager_runs_the_vendor_the_visibility_rules_choose(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        if argv == ["amd-smi", "list", "-e"]:
            return "GPU: 0\n    HIP_ID: 4\n"
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4")

    # NVIDIA was requested and HIP id 4 matches. Do not run ROCm.
    with pytest.raises(
        RuntimeError,
        match="NVIDIA platform was requested but ROCm devices were selected",
    ):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="nvidia",
            log_dir=tmp_path / "nvidia-requested",
        )

    # No platform was requested. HIP id 4 is listed, so the run is ROCm.
    rocm_manager = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        log_dir=tmp_path / "rocm",
    )
    assert isinstance(rocm_manager.worker_runner, ROCmWorkerRunner)
    assert rocm_manager.gpu_ids == [4]
    assert rocm_manager.worker_kwargs["target_platform"] == "rocm"

    # No ROCm mask on a node where nvidia-smi lists GPUs: a requested ROCm
    # platform still reads the amd-smi HIP ids.
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    requested_open = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        target_platform="rocm",
        log_dir=tmp_path / "rocm-no-mask",
    )
    assert isinstance(requested_open.worker_runner, ROCmWorkerRunner)
    assert requested_open.gpu_ids == [4]

    # A CUDA mask on that node names NVIDIA devices. A requested ROCm platform
    # ignores it and keeps the HIP ids.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    cuda_masked = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        target_platform="rocm",
        log_dir=tmp_path / "rocm-cuda-mask",
    )
    assert cuda_masked.gpu_ids == [4]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")

    # Explicit ids are the caller's choice. Detection still checks the config
    # vendor, and a requested ROCm platform is not rejected for NVIDIA.
    explicit = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        gpu_ids=[1],
        target_platform="rocm",
        log_dir=tmp_path / "rocm-explicit",
    )
    assert explicit.gpu_ids == [1]

    # A ROCm mask selects the amd-smi HIP ids for a requested ROCm platform.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4")
    requested_open = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        target_platform="rocm",
        log_dir=tmp_path / "rocm-open",
    )
    assert isinstance(requested_open.worker_runner, ROCmWorkerRunner)
    assert requested_open.gpu_ids == [4]

    # A caller target that names another vendor stops the run before profiling.
    with pytest.raises(RuntimeError, match="Detected rocm GPUs"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            target_platform="cuda",
            log_dir=tmp_path / "rocm-keep-target",
        )

    # 9 matches nothing. The request stays on ROCm and does not use NVIDIA.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(RuntimeError, match="no devices are visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            log_dir=tmp_path / "rocm-miss",
        )

    # Without a platform, a ROCm mask that matches nothing does not switch
    # to the NVIDIA GPUs that nvidia-smi lists.
    with pytest.raises(RuntimeError, match="no GPU visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            log_dir=tmp_path / "auto-miss",
        )


def test_cuda_visible_devices_masks_amd_without_nvidia_smi(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.rocm import ROCmWorkerRunner

    enumerated = _amd_enum(1, 3)

    def query(argv):
        if argv == ["amd-smi", "list", "-e"]:
            return enumerated
        return None

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    _hide_rocm_masks(monkeypatch)

    manager = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="rocm",
        log_dir=tmp_path / "amd-only",
    )
    assert isinstance(manager.worker_runner, ROCmWorkerRunner)
    assert manager.gpu_ids == [3]
    assert manager.worker_kwargs["target_platform"] == "rocm"
    # Construction leaves the caller's mask alone.
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    with manager._without_caller_cuda_mask():
        assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"

    # HIP id 0 is not listed, so the mask selects nothing and AMD stops.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="no devices are visible"):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            log_dir=tmp_path / "amd-miss",
        )


def test_explicit_nvidia_without_listed_gpus_does_not_invent_one(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)
    with pytest.raises(
        RuntimeError, match="NVIDIA platform was requested but no devices are visible"
    ):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="nvidia",
            log_dir=tmp_path / "no-gpu",
        )


def test_noop_platform_does_not_need_a_gpu(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager
    from triton_kernel_agent.platform.noop import (
        NoOpProfiler,
        NoOpVerifier,
        NoOpWorkerRunner,
    )
    from triton_kernel_agent.platform.nvidia import NvidiaVerifier

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _hide_rocm_masks(monkeypatch)
    monkeypatch.setattr("triton_kernel_agent.platform.rocm._find_amd_smi", lambda: None)
    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", lambda argv: None)

    dry = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="noop",
        log_dir=tmp_path / "noop",
    )
    assert isinstance(dry.verifier, NoOpVerifier)
    assert isinstance(dry.worker_runner, NoOpWorkerRunner)
    assert isinstance(dry._mgr_profiler, NoOpProfiler)
    assert dry.gpu_ids == [0]

    def query(argv):
        if argv[0] == "nvidia-smi":
            return "0\n1\n"
        return None

    monkeypatch.setattr("triton_kernel_agent.opt_manager._query_smi", query)
    listed = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform="noop",
        log_dir=tmp_path / "noop-listed",
    )
    assert isinstance(listed.verifier, NoOpVerifier)
    assert isinstance(listed._mgr_profiler, NoOpProfiler)
    assert listed.gpu_ids == [0]

    mixed = {
        "verifier": "nvidia",
        "benchmarker": "nvidia",
        "worker_runner": "nvidia",
        "specs_provider": "nvidia",
        "profiler": "noop",
        "roofline_analyzer": "noop",
        "bottleneck_analyzer": "noop",
        "rag_prescriber": "noop",
    }
    kept = OptimizationManager(
        strategy="greedy",
        num_workers=1,
        platform=mixed,
        log_dir=tmp_path / "mixed",
    )
    assert isinstance(kept.verifier, NvidiaVerifier)
    assert isinstance(kept._mgr_profiler, NoOpProfiler)
    assert kept.worker_kwargs["platform_config"]["profiler"] == "noop"
    assert kept.worker_kwargs["target_platform"] == "cuda"
    assert kept.gpu_ids == [0, 1]


def test_memory_sol_is_traffic_divided_by_peak():
    analyzer = ROCmRooflineAnalyzer()
    slow = analyzer.analyze(
        ncu_metrics={
            "fetch_size_kb": 4194304,
            "duration_ms": 2.4,
            "peak_memory_bw_gbps": 5300,
            "valu_utilization_pct": 20.0,
            "memory_bound_pct": 80.0,
            "tcc_cache_hit_rate_pct": 10.0,
        }
    )
    assert slow.memory_sol_pct == pytest.approx(33.77, abs=0.01)
    assert slow.efficiency_pct == 0.0
    assert slow.compute_sol_pct == 0.0
    assert slow.compute_sol_measured is False
    assert slow.at_roofline is False
    assert slow.bottleneck == "unknown"
    from kernel_perf_agent.kernel_opt.roofline.rocm_roofline import (
        format_rocm_roofline_summary,
    )

    summary = format_rocm_roofline_summary(slow)
    assert slow.memory_sol_measured is True
    assert slow.memory_sol_from_traffic is True
    assert "Compute SOL:" not in summary
    assert "Memory SOL:" in summary
    assert "traffic / peak bandwidth" in summary
    assert "underutilized" not in summary

    both_low = analyzer.analyze(
        ncu_metrics={"compute_sol_pct": 10.0, "memory_sol_pct": 20.0}
    )
    assert both_low.compute_sol_measured is True
    assert both_low.memory_sol_measured is True
    assert both_low.bottleneck == "underutilized"

    saturated = analyzer.analyze(
        ncu_metrics={
            "fetch_size_kb": 4194304,
            "duration_ms": 0.4,
            "peak_memory_bw_gbps": 5300,
        }
    )
    assert saturated.at_roofline is False
    assert saturated.bottleneck == "unknown"
    assert saturated.memory_sol_measured is True
    saturated_summary = format_rocm_roofline_summary(saturated)
    assert "Status: AT ROOFLINE" not in saturated_summary
    assert "Memory SOL:" in saturated_summary
    assert "SOL Efficiency:" not in saturated_summary
    assert "heuristic" not in saturated_summary

    mix_only = analyzer.analyze(
        ncu_metrics={
            "valu_utilization_pct": 20.0,
            "memory_bound_pct": 80.0,
        }
    )
    assert mix_only.efficiency_pct == 0.0
    assert mix_only.memory_sol_measured is False
    assert mix_only.compute_sol_measured is False
    assert mix_only.bottleneck == "unknown"
    assert mix_only.at_roofline is False
    assert mix_only.valu_utilization_pct == 20.0
    assert mix_only.memory_bound_pct == 80.0
    mix_summary = format_rocm_roofline_summary(mix_only)
    assert "Memory SOL:" not in mix_summary
    assert "Compute SOL:" not in mix_summary
    assert "SOL Efficiency:" not in mix_summary
    assert "underutilized" not in mix_summary

    from types import SimpleNamespace

    from jinja2 import Environment, FileSystemLoader

    env = Environment(
        loader=FileSystemLoader("triton_kernel_agent/templates"),
    )
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    prompt = env.get_template("kernel_optimization.j2").render(
        pytorch_baseline_ms=1.0,
        roofline=mix_only.to_dict(),
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    roofline_section = prompt.split("## ROOFLINE ANALYSIS")[1].split("## BOTTLENECK")[0]
    assert "Primary Bottleneck: UNKNOWN" in roofline_section
    assert "Efficiency:" not in roofline_section
    assert "Memory SOL:" not in roofline_section
    assert "Compute SOL:" not in roofline_section
    assert "At Roofline:" not in roofline_section

    attempt = SimpleNamespace(
        round_num=1,
        bottleneck_category="underutilized",
        root_cause="c",
        recommended_fix="f",
        config_changes={},
        time_before_ms=1.0,
        time_after_ms=1.0,
        improvement_pct=0.0,
        compute_sol_pct=0.0,
        compute_sol_measured=False,
        memory_sol_pct=0.0,
        memory_sol_measured=False,
        passed_verification=True,
        error_message=None,
    )
    reflexion = env.get_template("reflexion_prompt.j2").render(attempt=attempt)
    assert "NCU SOL: not measured" in reflexion

    nvidia = {
        "bottleneck": "compute",
        "compute_sol_pct": 70.0,
        "memory_sol_pct": 20.0,
        "efficiency_pct": 70.0,
        "headroom_pct": 30.0,
        "at_roofline": False,
        "uses_tensor_cores": True,
        "warnings": [],
    }
    nvidia_prompt = env.get_template("kernel_optimization.j2").render(
        pytorch_baseline_ms=1.0,
        roofline=nvidia,
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    nvidia_section = nvidia_prompt.split("## ROOFLINE ANALYSIS")[1].split(
        "## BOTTLENECK"
    )[0]
    assert "Compute SOL: 70.0%" in nvidia_section
    assert "Memory SOL: 20.0%" in nvidia_section
    assert "Efficiency: 70.0%" in nvidia_section
    assert "At Roofline: No" in nvidia_section

    supplied = analyzer.analyze(
        ncu_metrics={"compute_sol_pct": 70.0, "memory_sol_pct": 20.0}
    )
    assert supplied.memory_sol_measured is True
    assert supplied.memory_sol_from_traffic is False
    supplied_summary = format_rocm_roofline_summary(supplied)
    assert "Memory SOL:" in supplied_summary
    assert "traffic / peak bandwidth" not in supplied_summary


def test_memory_only_result_does_not_show_or_use_efficiency():
    from jinja2 import Environment, FileSystemLoader

    saturated_metrics = {
        "fetch_size_kb": 4194304,
        "duration_ms": 0.4,
        "peak_memory_bw_gbps": 5300,
    }
    analyzer = ROCmRooflineAnalyzer(
        config=ROCmRooflineConfig(early_stop=True, convergence_rounds=2)
    )
    saturated = analyzer.analyze(ncu_metrics=saturated_metrics)
    assert saturated.memory_sol_pct == 100.0
    assert saturated.compute_sol_measured is False

    for _ in range(5):
        stop, _reason = analyzer.should_stop(saturated)
        assert stop is False

    env = Environment(loader=FileSystemLoader("triton_kernel_agent/templates"))
    bottleneck = SimpleNamespace(
        category="memory",
        summary="s",
        reasoning="r",
        root_cause=SimpleNamespace(cause="c", evidence=[]),
        recommended_fix=SimpleNamespace(fix="f", rationale=""),
    )
    prompt = env.get_template("kernel_optimization.j2").render(
        pytorch_baseline_ms=1.0,
        roofline=saturated.to_dict(),
        kernel_code="pass",
        bottleneck=bottleneck,
        problem_description="p",
    )
    section = prompt.split("## ROOFLINE ANALYSIS")[1].split("## BOTTLENECK")[0]
    assert "Primary Bottleneck: UNKNOWN" in section
    assert "Memory SOL: 100.0%" in section
    assert "Compute SOL:" not in section
    assert "Efficiency:" not in section
    assert "Headroom:" not in section
    assert "At Roofline:" not in section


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


def test_create_kwargs_keep_temperature_in_extra_body():
    from utils.providers.anthropic_provider import AnthropicProvider

    params = AnthropicProvider._create_kwargs(
        SimpleNamespace(get_max_tokens_limit=lambda _name: 8192),
        "claude-opus-4-6",
        [{"role": "user", "content": "hi"}],
        0.0,
        high_reasoning_effort=True,
    )
    assert params["extra_body"] == {"temperature": 0.0}
    assert "output_config" not in params


def test_get_response_forwards_temperature_once():
    from utils.providers.anthropic_provider import AnthropicProvider

    captured = {}

    class _Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(text="ok")])

    provider = AnthropicProvider.__new__(AnthropicProvider)
    provider.client = SimpleNamespace(messages=_Messages())
    provider.is_available = lambda: True
    provider.get_max_tokens_limit = lambda _name: 8192
    response = provider.get_response(
        "claude-opus-4-6",
        [{"role": "user", "content": "hi"}],
        temperature=0.8,
        high_reasoning_effort=True,
    )
    assert response.content == "ok"
    assert captured["extra_body"] == {"temperature": 0.8}
    assert "temperature" not in captured
    assert "output_config" not in captured


def test_requested_rocm_on_nvidia_only_host_selects_nvidia(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_manager import OptimizationManager

    monkeypatch.setattr(
        "triton_kernel_agent.platform.rocm._find_amd_smi", lambda: "amd-smi"
    )
    monkeypatch.setattr(
        "triton_kernel_agent.opt_manager._query_smi",
        lambda argv: "0\n1\n" if argv[0] == "nvidia-smi" else None,
    )
    monkeypatch.setattr("triton_kernel_agent.opt_manager._amd_smi_hip_ids", list)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(
        RuntimeError,
        match="ROCm platform was requested but NVIDIA devices were selected",
    ):
        OptimizationManager(
            strategy="greedy",
            num_workers=1,
            platform="rocm",
            log_dir=tmp_path / "rocm-on-nvidia-only",
        )
