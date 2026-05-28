import platform

import onnxruntime as ort

_LABELS = {
    "DmlExecutionProvider": "GPU (DirectML)",
    "QNNExecutionProvider": "NPU (QNN)",
    "CPUExecutionProvider": "CPU",
}


def select_providers():
    """Ordered ONNX Runtime execution providers to try on this machine.

    ORT falls back to the next provider automatically if one fails to init.
    """
    machine = platform.machine().lower()
    available = set(ort.get_available_providers())
    if machine in ("arm64", "aarch64"):
        preferred = ["QNNExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
    selected = [p for p in preferred if p in available]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def expected_device_label():
    """Label for the provider we expect to use, without loading a model."""
    first = select_providers()[0]
    return _LABELS.get(first, first)


def device_label(session):
    """Label for the provider a live ORT session actually selected."""
    first = session.get_providers()[0]
    return _LABELS.get(first, first)
