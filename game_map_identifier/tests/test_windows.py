from types import SimpleNamespace

from src.windows import enable_physical_pixel_coordinates


def test_enable_physical_pixel_coordinates_uses_per_monitor_awareness(monkeypatch) -> None:
    calls: list[int] = []
    windll = SimpleNamespace(
        shcore=SimpleNamespace(SetProcessDpiAwareness=lambda value: calls.append(value)),
        user32=SimpleNamespace(SetProcessDPIAware=lambda: calls.append(-1)),
    )
    monkeypatch.setattr("src.windows.os.name", "nt")
    monkeypatch.setattr("src.windows.ctypes.windll", windll, raising=False)

    enable_physical_pixel_coordinates()

    assert calls == [2]


def test_enable_physical_pixel_coordinates_falls_back_on_older_windows(monkeypatch) -> None:
    calls: list[str] = []

    def unsupported(_value: int) -> None:
        raise AttributeError

    windll = SimpleNamespace(
        shcore=SimpleNamespace(SetProcessDpiAwareness=unsupported),
        user32=SimpleNamespace(SetProcessDPIAware=lambda: calls.append("system")),
    )
    monkeypatch.setattr("src.windows.os.name", "nt")
    monkeypatch.setattr("src.windows.ctypes.windll", windll, raising=False)

    enable_physical_pixel_coordinates()

    assert calls == ["system"]
