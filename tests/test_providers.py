import platform

import onnxruntime as ort

from engine import providers


def test_select_providers_x64(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert providers.select_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_select_providers_arm(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["QNNExecutionProvider", "CPUExecutionProvider"])
    assert providers.select_providers() == ["QNNExecutionProvider", "CPUExecutionProvider"]


def test_select_providers_cpu_only_fallback(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert providers.select_providers() == ["CPUExecutionProvider"]


def test_expected_device_label(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert providers.expected_device_label() == "GPU (DirectML)"
