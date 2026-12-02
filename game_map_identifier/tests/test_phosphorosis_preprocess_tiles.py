import numpy as np
import pytest
from test_phosphorosis_locked_preview import stub_localizer


@pytest.mark.parametrize('enabled', [True, False])
def test_phosphorosis_enables_observation_tiles_without_changing_templates(monkeypatch, enabled):
    engine, _ = stub_localizer(monkeypatch)
    if not enabled:
        engine.shared.app = dict(engine.shared.app, phosphorosis_tiled_marker_fill=False)
    original = engine.shared.localizer.localize_image
    seen = []
    def locate(*args, **kwargs):
        seen.append(kwargs['config_data']['preprocess']['semantic_marker_fill_tiles_enabled'])
        return original(*args, **kwargs)
    monkeypatch.setattr(engine.shared.localizer, 'localize_image', locate)
    engine.match(np.zeros((120,160,3),np.uint8), locked_map='12', game_view=True)
    assert seen and all(value is enabled for value in seen)
    assert not engine.shared.template_config.get('preprocess', {}).get('semantic_marker_fill_tiles_enabled', False)
