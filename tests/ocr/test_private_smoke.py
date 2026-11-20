import subprocess
import sys

from scripts import smoke_test


def test_quiet_backends_hides_python_and_native_output():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; from scripts.smoke_test import quiet_backends; "
                'exec(\'with quiet_backends():\\n print(\\"SYNTHETIC-PRIVATE\\")'
                '\\n os.write(1,b\\"SYNTHETIC-PRIVATE\\")'
                "\\n os.write(2,b\\\"SYNTHETIC-PRIVATE\\\")'); print('SAFE')"
            ),
        ],
        cwd=smoke_test.ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.strip() == "SAFE"
    assert result.stderr == ""


async def test_missing_private_samples_report_metadata_only(monkeypatch, tmp_path, registry):
    monkeypatch.setattr(smoke_test, "ROOT", tmp_path)
    monkeypatch.setattr("src.engines.registry.EngineRegistry", lambda: registry)
    result = await smoke_test.smoke()
    assert result["health_http_status"] == 200
    assert result["samples"] == [
        {"document_type": kind, "result": "sample_missing"} for kind in ("KTP", "SIM", "KTM")
    ]
    assert registry.closed
