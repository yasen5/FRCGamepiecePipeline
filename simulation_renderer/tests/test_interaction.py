"""Placement-to-document pipeline and pivotal driving integration."""
from pathlib import Path
import numpy as np
import pytest
from simulation_renderer.camera import transform
from simulation_renderer.interaction import place, vertices
from simulation_renderer.model import Scene, Piece, GamepiecePlacement, default_cone, default_coral, load_scene, scene_json
from simulation_renderer.paths import FIELD_DIR


@pytest.mark.parametrize('asset', ['cone', 'cube', 'coral'])
def test_placement_document_pipeline(tmp_path: Path, asset: str) -> None:
    piece = default_cone() if asset == 'cone' else default_coral() if asset == 'coral' else Piece(name='Cube',
        path=str(FIELD_DIR / 'model_1.glb'), import_rotation=(90, 0, 0), gamepiece=GamepiecePlacement())
    assert piece.gamepiece is not None
    for scale in (.5, 1.5):
        piece.scale = scale
        for stance in ('upright', 'fallen'):
            piece.gamepiece.stance = stance
            for theta in (0., 63., 180.):
                piece.gamepiece.theta = theta
                place(piece, 4, 3)
                matrix = transform(piece.position, piece.rotation) @ transform((0, 0, 0), piece.import_rotation)
                points = vertices(piece.path, Path(piece.path).stat().st_mtime_ns)*scale
                world = points @ matrix[:3, :3].T + matrix[:3, 3]
                assert world[:, 2].min() == pytest.approx(0, abs=1e-10)
                destination = tmp_path/'scene.json'
                destination.write_text(scene_json(Scene(pieces=[piece]), destination))
                restored = load_scene(destination).pieces[0]
                assert restored.gamepiece == piece.gamepiece
                assert restored.position == piece.position
                assert restored.rotation == piece.rotation
                assert restored.material == piece.material


def test_coral_end_landmarks_follow_pipe_axis() -> None:
    from simulation_renderer.keypoints import world_points

    piece = default_coral()
    assert piece.gamepiece is not None
    ends = [(0., 0., 0.), (.30162501, 0., 0.)]
    place(piece, 4, 3)
    bottom, top = world_points(ends, piece.position, piece.rotation, piece.import_rotation)
    np.testing.assert_allclose(bottom, (4, 3, 0), atol=1e-9)
    np.testing.assert_allclose(top, (4, 3, .30162501), atol=1e-9)
    piece.gamepiece.stance = 'fallen'
    place(piece, 4, 3)
    first, second = world_points(ends, piece.position, piece.rotation, piece.import_rotation)
    assert first[2] == pytest.approx(.05715, abs=1e-4) and second[2] == pytest.approx(first[2])
    assert np.linalg.norm(second - first) == pytest.approx(.30162501)
