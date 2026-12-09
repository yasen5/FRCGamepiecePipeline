"""Export a parametric fabric-wrapped rectangular FRC bumper as a Y-up GLB."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from trimesh import Trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .model import Alliance

COLORS: dict[Alliance, tuple[int, int, int]] = {
    'red': (177, 23, 43),
    'blue': (23, 71, 185),
}
INCH = 0.0254
CORNER_RADIUS = 0.002
WEAVE_REPEAT = 0.025


@dataclass(frozen=True)
class Fit:
    """Inner chassis opening, bottom clearance, fabric height and depth in meters."""
    length: float
    width: float
    bottom: float = 0.045
    height: float = 5 * INCH
    depth: float = 3.25 * INCH
    center_x: float = 0.0
    center_z: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError('Bumper dimensions must be finite')
        if min(self.length, self.width) <= 2 * CORNER_RADIUS:
            raise ValueError('The inner opening must be wider than two corner radii')
        if min(self.height, self.depth) <= 0 or self.bottom < 0:
            raise ValueError('Bumper height and depth must be positive and clearance nonnegative')


def fabric(color: Alliance) -> Image.Image:
    """Tile a synthetic basket weave using sRGB fabric colors."""
    y, x = np.mgrid[0:128, 0:128] / 8
    warp = np.cos(np.pi * x) ** 2
    weft = np.cos(np.pi * y) ** 2
    over = np.where((np.floor(x + .5) + np.floor(y + .5)) % 2 == 0, warp, weft)
    modulation = 0.92 + 0.13 * over + 0.04 * (warp + weft)
    rgb = modulation[..., None] * np.array(COLORS[color])
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def profile(fit: Fit) -> NDArray[np.float64]:
    """Return the closed (radial offset, height) profile, counterclockwise."""
    radius = min(.025, .32 * fit.depth, .3 * fit.height)
    half = fit.height / 2
    rounding = np.linspace(0, np.pi / 2, 11)
    outer_low = np.column_stack((
        fit.depth - radius + radius * np.sin(rounding),
        radius - radius * np.cos(rounding),
    ))
    seam_width = min(.004, .05 * fit.height)
    seam_depth = min(.002, .04 * fit.depth)
    outer_middle = [
        (fit.depth, half - seam_width),
        (fit.depth - seam_depth, half),
        (fit.depth, half + seam_width),
    ]
    outer_high = outer_low[::-1] * (1, -1) + (0, fit.height)
    return np.vstack(((0, 0), outer_low, outer_middle, outer_high, (0, fit.height), (0, 0)))


def perimeter(fit: Fit) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return matching XZ corner centers and radial unit vectors for every ring."""
    half_x = fit.length / 2 - CORNER_RADIUS
    half_z = fit.width / 2 - CORNER_RADIUS
    corners = np.array([(half_x, half_z), (-half_x, half_z), (-half_x, -half_z), (half_x, -half_z)])
    centers = np.repeat(corners + (fit.center_x, fit.center_z), 13, axis=0)
    angles = np.concatenate([np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 13) for i in range(4)])
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.vstack((centers, centers[0])), np.vstack((normals, normals[0]))


def distances(points: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def build(fit: Fit, color: Alliance) -> Trimesh:
    section = profile(fit)
    centers, normals = perimeter(fit)
    radial = section[:, 0] + CORNER_RADIUS
    xz = centers[None, :, :] + radial[:, None, None] * normals[None, :, :]
    height = np.broadcast_to((fit.bottom + section[:, 1])[:, None], xz.shape[:2])
    vertices = np.stack((xz[..., 0], height, xz[..., 1]), axis=-1)
    rows, columns = height.shape
    grid = np.arange(rows * columns).reshape(rows, columns)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    faces = np.concatenate((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    u = distances(centers + (CORNER_RADIUS + fit.depth) * normals)
    v = distances(section)
    # Use whole texture repeats so the weave joins at both UV seams.
    u *= round(u[-1] / WEAVE_REPEAT) / u[-1]
    v *= max(1, round(v[-1] / WEAVE_REPEAT)) / v[-1]
    uv = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)

    # Weld only the normal indices so the baked mesh keeps its UV seams.
    index = grid.copy()
    index[-1, :] = index[0, :]
    index[:, -1] = index[:, 0]
    flat_vertices = vertices.reshape(-1, 3)
    triangles = flat_vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if np.einsum('ij,ij->', triangles[:, 0], face_normals) < 0:
        faces = faces[:, ::-1]
        face_normals *= -1
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    vertex_normals = np.zeros_like(flat_vertices)
    for corner in index.ravel()[faces].T:
        np.add.at(vertex_normals, corner, face_normals)
    vertex_normals = vertex_normals[index.ravel()]
    vertex_normals /= np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    material = PBRMaterial(
        name=f'{color.title()} alliance woven fabric',
        baseColorTexture=fabric(color),
        metallicFactor=0.0,
        roughnessFactor=0.93,
    )
    return Trimesh(
        vertices=flat_vertices, faces=faces, process=False, vertex_normals=vertex_normals,
        visual=TextureVisuals(uv=uv, material=material),
    )



def number_mesh(fit: Fit, number: int) -> Trimesh:
    """White bold lettering on the four outward faces of the Y-up bumper."""
    if not 0 <= number <= 999:
        raise ValueError('Bumper number must be between 0 and 999')
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 42)
    except OSError:
        font = ImageFont.load_default(size=42)
    label = str(number)
    left, top, right, bottom = font.getbbox(label, stroke_width=1)
    mask = Image.new('L', (int(right - left), int(bottom - top)))
    ImageDraw.Draw(mask).text((-left, -top), label, font=font, fill=255, stroke_width=1)
    pixels = np.asarray(mask) >= 128
    # Turn each run into a quad. This keeps the cloth and the text opaque in the ray tracer.
    quads: list[tuple[int, int, int]] = []
    for row, line in enumerate(pixels):
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        quads.extend((row, int(start), int(end)) for start, end in zip(edges[::2], edges[1::2], strict=True))

    text_height = min(.078, fit.height * .66)
    scale = text_height / mask.height
    center_y = fit.bottom + fit.height / 2
    center = np.array([fit.center_x, center_y, fit.center_z])
    points: list[NDArray[np.float64]] = []
    faces: list[tuple[int, int, int]] = []
    for nx, nz in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        half_extent = (fit.length if nx else fit.width) / 2
        outward = np.array([nx, 0, nz])
        rightward = np.array([nz, 0, -nx])
        face_center = center + outward * (half_extent + fit.depth + .0006)
        for row, start, end in quads:
            index = len(points)
            for x, y in ((start, row + 1), (end, row + 1), (end, row), (start, row)):
                point = face_center + rightward * ((x - mask.width / 2) * scale)
                point[1] += (mask.height / 2 - y) * scale
                points.append(point)
            faces.extend(((index, index + 1, index + 2), (index, index + 2, index + 3)))
    material = PBRMaterial(name='White bold bumper number', baseColorFactor=[255, 255, 255, 255],
                           metallicFactor=0.0, roughnessFactor=.85)
    return Trimesh(vertices=points, faces=faces, process=False, visual=TextureVisuals(material=material))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--length', type=float, required=True, help='inner opening along X, in meters')
    parser.add_argument('--width', type=float, required=True, help='inner opening along Z, in meters')
    parser.add_argument('--bottom', type=float, default=Fit.bottom, help='floor clearance in meters')
    parser.add_argument('--height', type=float, default=Fit.height, help='fabric height in meters')
    parser.add_argument('--depth', type=float, default=Fit.depth, help='outward projection in meters')
    parser.add_argument('--color', choices=('red', 'blue'), required=True)
    args = parser.parse_args()
    build(Fit(args.length, args.width, args.bottom, args.height, args.depth), args.color).export(args.output)


if __name__ == '__main__':
    main()
