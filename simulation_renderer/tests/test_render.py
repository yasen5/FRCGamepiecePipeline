"""Explicit opt-in full GPU pipeline; failures must not silently skip as successes."""
import os
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from simulation_renderer.camera_effect_parameters import CameraEffectRanges
from simulation_renderer.camera_effects import sample_camera_effects
from simulation_renderer.model import Piece, Scene, default_cone, load_scene
from simulation_renderer.paths import FIELD_DIR
from simulation_renderer.renderer import RenderService
from tests.test_camera import calibration


@pytest.mark.skipif(os.environ.get('FRC_GPU_TEST') != '1', reason='Set FRC_GPU_TEST=1 on a Vulkan GPU host')
def test_full_pipeline(tmp_path: Path) -> None:
    state = Scene(calibration=calibration(), pieces=[
        default_cone(),
        Piece(name='cube', path=str(FIELD_DIR / 'model_1.glb'), position=(4, 4.5, 0), import_rotation=(90, 0, 0))])
    service = RenderService()
    try:
        path = tmp_path/'frame.png'
        service.executor.submit(service.export, state, path).result()
        first = np.asarray(Image.open(path))
        assert first.shape == (800, 1280, 3)
        assert first.std() > 1
        reloaded = load_scene(path.with_suffix('.json'))
        second = service.executor.submit(service.render, reloaded).result()
        assert np.mean(np.abs(first.astype(float)-second.astype(float))) < 3
        assert reloaded.render_settings == state.render_settings
        assert all(light.kind == "area" for light in reloaded.lights)

        state.field_appearance = 'plywood'
        plywood = service.executor.submit(service.render, state).result()
        assert np.mean(np.abs(first.astype(float) - plywood.astype(float))) > 1
        state.camera_effects_seed = 42
        effect_path = tmp_path / 'practice-frame.png'
        service.executor.submit(service.export, state, effect_path).result()
        effects = np.asarray(Image.open(effect_path))
        assert effects.shape == plywood.shape
        assert np.mean(np.abs(plywood.astype(float) - effects.astype(float))) > 3
        effect_scene = load_scene(effect_path.with_suffix('.json'))
        assert effect_scene.field_appearance == 'plywood'
        assert effect_scene.camera_effects_seed == 42
        replay = service.executor.submit(service.render, effect_scene).result()
        assert np.mean(np.abs(effects.astype(float) - replay.astype(float))) < 3

        state.camera_effects = sample_camera_effects(42, CameraEffectRanges(exposure=(.45, .45)))
        tuned_path = tmp_path / 'tuned-frame.png'
        service.executor.submit(service.export, state, tuned_path).result()
        tuned_scene = load_scene(tuned_path.with_suffix('.json'))
        assert tuned_scene.camera_effects == state.camera_effects
        tuned = np.asarray(Image.open(tuned_path))
        assert tuned.shape == plywood.shape
        assert np.mean(tuned) < np.mean(plywood)
        replay = service.executor.submit(service.render, tuned_scene).result()
        assert np.mean(np.abs(tuned.astype(float) - replay.astype(float))) < 3

        state = reloaded
        state.robot_xy_heading = (2.5, 4, 10)
        state.pieces[0].rotation = (0, 0, 45)
        state.lights[0].direction = (-.5, .4, -1)
        changed = service.executor.submit(service.render, state).result()
        assert np.mean(np.abs(first.astype(float)-changed.astype(float))) > .1
    finally:
        service.executor.shutdown()
