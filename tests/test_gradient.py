import pytest

from gundam_interface import GundamInterface, GundamLoader, GundamRuntime


@pytest.mark.parametrize(
    ("enableGradient", "configuredGradient", "expectedGradient"),
    [(True, False, True), (False, True, False), (None, True, True)],
)
def test_runtime_gradient_override(
    gundam_test_inputs, request, tmp_path, enableGradient, configuredGradient, expectedGradient
) -> None:
    overridePath = tmp_path / "minimizer.yaml"
    overridePath.write_text(
        "fitterEngineConfig:\n"
        "  mcmcConfig:\n"
        f"    useAnalyticGradient: {str(configuredGradient).lower()}\n",
        encoding="utf-8",
    )
    runtime = GundamRuntime(
        loader=GundamLoader(gundamLibPath=request.config.getoption("--gundam-lib-path")),
        workDir=gundam_test_inputs.configPath.parent,
        configPath=gundam_test_inputs.configPath,
        overrideList=[overridePath],
        enableGradient=enableGradient,
    )

    restored = GundamRuntime.fromDict(runtime.toDict())
    assert restored.enableGradient is enableGradient
    interface = GundamInterface(runtime=restored)
    interface.configure()
    interface.initialize()

    assert interface.engine.getMinimizer().isUsingAnalyticGradient() is expectedGradient
