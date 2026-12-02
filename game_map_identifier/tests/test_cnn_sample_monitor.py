from types import SimpleNamespace
import pytest
from tools.cnn_sample_labeler import CNNSampleLabeler


class Value:
    def set(self, value):
        self.value = value


@pytest.mark.parametrize("running,paused,expected_group,expected_state,expected_count", [
    (False, False, "selected", "已停止", "5"),
    (True, False, "active", "采集中", "12"),
    (True, True, "active", "已暂停", "12"),
])
def test_monitor_uses_actual_save_group_and_state(running, paused, expected_group, expected_state, expected_count):
    h = SimpleNamespace(monitor_window=object(), running=running, paused=paused,
                        active_map_id="active", _selected_map_id=lambda: "selected",
                        _label_text=lambda value: value, group_counts={"active": 12, "selected": 5},
                        monitor_group_var=Value(), monitor_state_var=Value(), monitor_count_var=Value(),
                        monitor_state_label=SimpleNamespace(configure=lambda **kw: None),
                        monitor_pause_button=SimpleNamespace(configure=lambda **kw: None),
                        monitor_stop_button=SimpleNamespace(configure=lambda **kw: None))
    CNNSampleLabeler._refresh_monitor(h)
    assert expected_group in h.monitor_group_var.value
    assert expected_state in h.monitor_state_var.value
    assert expected_count in h.monitor_count_var.value


def test_monitor_refresh_before_window_creation_is_safe():
    CNNSampleLabeler._refresh_monitor(SimpleNamespace())
