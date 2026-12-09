"""Procedural neutral carpet and plywood practice-wall materials."""
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .field import FieldConfig
from .model import FieldAppearance, TexturedAppearance

Rgb = tuple[int, int, int]  # sRGB bytes

WALL_COLORS: dict[TexturedAppearance, Rgb] = {
    'plywood': (182, 141, 98),
    'terracotta': (172, 112, 67),
    'teal': (140, 98, 65),
    'olive': (164, 133, 89),
    'blue': (129, 100, 74),
    'plum': (149, 106, 77),
}
CARPET_GRAY: Rgb = (146, 146, 146)
TILE_METERS = 1.22
# CHARGED UP driver-station panels and perimeter infill, respectively.
END_PANELS = {'FE-00004-01', 'FE-00012'}
SIDE_PANELS = {'FE-00008', 'FE-00009', 'FE-00010'}


def surface_texture(name: str, color: Rgb, *, wood: bool) -> PBRMaterial:
    size = 512
    rng = np.random.default_rng(151 if wood else 2025)
    noise = rng.normal(0, 1, (size, size))
    if wood:
        y, x = np.mgrid[:size, :size] * (2 * np.pi / size)
        # Periodic grain follows the long axis of each sheet.
        grain = y * 12 + 0.9 * np.sin(x) + 0.4 * np.sin(2 * x + 3 * y)
        variation = 0.07 * np.sin(grain) + 0.035 * np.sin(4 * grain) + 0.025 * noise
        variation[:2] -= 0.25  # seam between adjoining plywood sheets
    else:
        variation = 0.10 * noise
    rgb = np.clip(np.asarray(color) * (1 + variation[..., None]), 0, 255).astype(np.uint8)
    return PBRMaterial(name=name, baseColorTexture=Image.fromarray(rgb),
                       metallicFactor=0.0, roughnessFactor=0.95)


def apply_field_textures(model: trimesh.Scene, config: FieldConfig, appearance: FieldAppearance) -> None:
    carpet = surface_texture('Gray carpet', CARPET_GRAY, wood=False)
    wall = None
    if appearance != 'stock':
        wall = surface_texture(f'{appearance} plywood', WALL_COLORS[appearance], wood=True)
    to_world = config.world_transform()

    for node in model.graph.nodes_geometry:
        transform, geometry = model.graph[node]
        if not isinstance(geometry, str):
            continue
        name = geometry.split('_', 1)[0]
        if name == 'Carpet (FE-2023-01)':
            material, axes = carpet, [0, 1]
        elif wall is not None and name in END_PANELS | SIDE_PANELS:
            material, axes = wall, [1, 2] if name in END_PANELS else [0, 2]
        else:
            continue
        mesh = model.geometry[geometry]
        xyz = trimesh.transform_points(mesh.vertices, to_world @ transform)
        mesh.visual = TextureVisuals(uv=xyz[:, axes] / TILE_METERS, material=material)

    if wall is None:
        return

    # Practice-field plywood barriers sit outside the playable geometry. A light
    # gray upper wall gives the panels a realistic height and keeps the horizon enclosed.
    upper = surface_texture('Neutral upper wall', (178, 178, 178), wood=False)
    width, height = config.size_m
    margin = 0.6
    panels = [
        ((width / 2, -margin), (width + 2 * margin, 0.08), 0),
        ((width / 2, height + margin), (width + 2 * margin, 0.08), 0),
        ((-margin, height / 2), (0.08, height + 2 * margin), 1),
        ((width + margin, height / 2), (0.08, height + 2 * margin), 1),
    ]
    to_asset = np.linalg.inv(to_world)
    for index, (center, extents, axis) in enumerate(panels):
        for part, (bottom, top, material) in enumerate(((-0.1, 1.25, wall), (1.25, 6.0, upper))):
            panel = trimesh.creation.box(extents=(*extents, top - bottom))
            panel.apply_translation((*center, (bottom + top) / 2))
            panel.visual = TextureVisuals(uv=panel.vertices[:, [axis, 2]] / TILE_METERS, material=material)
            model.add_geometry(panel, node_name=f'practice-wall-{index}-{part}', transform=to_asset)
