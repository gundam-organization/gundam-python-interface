import pytest

from gundam_interface import GundamInterface, GundamLoader, GundamRuntime


def test_runtime_selects_cpu_backend(gundam_test_inputs, request) -> None:
    loader = GundamLoader(gundamLibPath=request.config.getoption("--gundam-lib-path"))
    runtime = GundamRuntime(
        loader=loader,
        workDir=gundam_test_inputs.configPath.parent,
        configPath=gundam_test_inputs.configPath,
        backend="cpu",
    )

    restored = GundamRuntime.fromDict(runtime.toDict())
    assert restored.backend == "CPU"

    interface = GundamInterface(runtime=restored)
    interface.configure()
    interface.initialize()

    manager = interface.engine.getBackendsManager()
    assert manager.hasBackend()
    assert manager.getType() == "CPU"


def test_runtime_rejects_unavailable_backend_before_reading_config(tmp_path, request) -> None:
    loader = GundamLoader(gundamLibPath=request.config.getoption("--gundam-lib-path"))

    with pytest.raises(ValueError, match="backend 'UNKNOWN' is unavailable"):
        GundamRuntime(
            loader=loader,
            workDir=tmp_path,
            configPath="missing.yaml",
            backend="unknown",
        )
