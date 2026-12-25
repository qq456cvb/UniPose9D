"""Exact 3D oriented bounding-box IoU via Sutherland-Hodgman polygon clipping."""
from __future__ import annotations

import numpy as np
from numpy.linalg import lstsq as _lstsq
import scipy.spatial as sp

EDGES = (
    [1, 5], [2, 6], [3, 7], [4, 8],  # x-axis
    [1, 3], [5, 7], [2, 4], [6, 8],  # y-axis
    [1, 2], [3, 4], [5, 6], [7, 8],  # z-axis
)

FACES = np.array([
    [5, 6, 8, 7],  # +x
    [1, 3, 4, 2],  # -x
    [3, 7, 8, 4],  # +y
    [1, 2, 6, 5],  # -y
    [2, 4, 8, 6],  # +z
    [1, 5, 7, 3],  # -z
])

NUM_KEYPOINTS = 9

_PLANE_EPS = 1e-6
_IN_FRONT = 1
_ON_PLANE = 0
_BEHIND = -1


class Box:
    """3D oriented bounding box represented by center + 8 corner vertices."""

    def __init__(self, vertices: np.ndarray):
        self._vertices = vertices
        self._rotation = None
        self._translation = None
        self._scale = None
        self._transformation = None
        self._volume = None

    @classmethod
    def scaled_axis_aligned_vertices(cls, scale: np.ndarray) -> np.ndarray:
        w, h, d = scale[0] / 2.0, scale[1] / 2.0, scale[2] / 2.0
        return np.array([
            [0.0, 0.0, 0.0],
            [-w, -h, -d], [-w, -h, +d], [-w, +h, -d], [-w, +h, +d],
            [+w, -h, -d], [+w, -h, +d], [+w, +h, -d], [+w, +h, +d],
        ])

    @classmethod
    def from_transformation(cls, rotation: np.ndarray, translation: np.ndarray, scale: np.ndarray) -> "Box":
        if rotation.size != 9:
            raise ValueError(f"Expected 3x3 rotation matrix, got shape {rotation.shape}")
        local = cls.scaled_axis_aligned_vertices(scale)
        t = translation.flatten()
        vertices = (rotation @ local.T).T + t
        return cls(vertices=vertices)

    @classmethod
    def fit(cls, vertices: np.ndarray):
        scale = np.zeros(3)
        for axis in range(3):
            for edge_id in range(4):
                begin, end = EDGES[axis * 4 + edge_id]
                scale[axis] += np.linalg.norm(vertices[begin, :] - vertices[end, :])
            scale[axis] /= 4.0
        x = cls.scaled_axis_aligned_vertices(scale)
        system = np.concatenate((x, np.ones((NUM_KEYPOINTS, 1))), axis=1)
        solution, _, _, _ = _lstsq(system, vertices, rcond=None)
        return solution[:3, :3].T, solution[3, :3], scale

    def _ensure_fitted(self):
        if self._rotation is None:
            self._rotation, self._translation, self._scale = self.fit(self._vertices)

    @property
    def vertices(self) -> np.ndarray:
        return self._vertices

    @property
    def rotation(self) -> np.ndarray:
        self._ensure_fitted()
        return self._rotation

    @property
    def translation(self) -> np.ndarray:
        self._ensure_fitted()
        return self._translation

    @property
    def scale(self) -> np.ndarray:
        self._ensure_fitted()
        return self._scale

    @property
    def transformation(self) -> np.ndarray:
        self._ensure_fitted()
        if self._transformation is None:
            T = np.identity(4)
            T[:3, :3] = self._rotation
            T[:3, 3] = self._translation
            self._transformation = T
        return self._transformation

    @property
    def volume(self) -> float:
        if self._volume is None:
            i = self._vertices[2, :] - self._vertices[1, :]
            j = self._vertices[3, :] - self._vertices[1, :]
            k = self._vertices[5, :] - self._vertices[1, :]
            self._volume = float(abs(np.linalg.det(np.array([i, j, k]))))
        return self._volume

    def apply_transformation(self, transformation: np.ndarray) -> "Box":
        new_R = np.matmul(transformation[:3, :3], self.rotation)
        new_t = transformation[:3, 3] + np.matmul(transformation[:3, :3], self.translation)
        return Box.from_transformation(new_R, new_t, self.scale)

    def inside(self, point: np.ndarray) -> bool:
        inv_T = np.linalg.inv(self.transformation)
        scale = self.scale
        p = np.matmul(inv_T[:3, :3], point) + inv_T[:3, 3]
        return bool(abs(p[0]) <= scale[0] / 2.0 and abs(p[1]) <= scale[1] / 2.0 and abs(p[2]) <= scale[2] / 2.0)


class IoU:
    """Exact 3D IoU between two oriented bounding boxes."""

    def __init__(self, box1: Box, box2: Box):
        self._box1 = box1
        self._box2 = box2
        self._intersection_points = []

    def iou(self) -> float:
        self._intersection_points = []
        self._compute_intersection_points(self._box1, self._box2)
        self._compute_intersection_points(self._box2, self._box1)
        if not self._intersection_points:
            return 0.0
        inter_vol = sp.ConvexHull(self._intersection_points).volume
        union_vol = self._box1.volume + self._box2.volume - inter_vol
        return float(inter_vol / union_vol)

    def _compute_intersection_points(self, box_src: Box, box_template: Box):
        inv_T = np.linalg.inv(box_src.transformation)
        src_aa = box_src.apply_transformation(inv_T)
        tmpl_in_src = box_template.apply_transformation(inv_T)
        for face in range(len(FACES)):
            indices = FACES[face, :]
            poly = [tmpl_in_src.vertices[indices[i], :] for i in range(4)]
            for pt in self._intersect_box_poly(src_aa, poly):
                self._intersection_points.append(np.matmul(box_src.rotation, pt) + box_src.translation)
        for pid in range(NUM_KEYPOINTS):
            v = tmpl_in_src.vertices[pid, :]
            if src_aa.inside(v):
                self._intersection_points.append(np.matmul(box_src.rotation, v) + box_src.translation)

    def _intersect_box_poly(self, box: Box, poly):
        for axis in range(3):
            poly = self._clip_poly(poly, box.vertices[1, :], 1.0, axis)
            poly = self._clip_poly(poly, box.vertices[8, :], -1.0, axis)
        return poly

    def _clip_poly(self, poly, plane, normal, axis):
        result = []
        if len(poly) <= 1:
            return result
        poly_in_plane = True
        for i, cur in enumerate(poly):
            prev = poly[(i + len(poly) - 1) % len(poly)]
            d1 = self._classify(prev, plane, normal, axis)
            d2 = self._classify(cur, plane, normal, axis)
            if d2 == _BEHIND:
                poly_in_plane = False
                if d1 == _IN_FRONT:
                    result.append(self._intersect(plane, prev, cur, axis))
                elif d1 == _ON_PLANE and (not result or not np.array_equal(result[-1], prev)):
                    result.append(prev)
            elif d2 == _IN_FRONT:
                poly_in_plane = False
                if d1 == _BEHIND:
                    result.append(self._intersect(plane, prev, cur, axis))
                elif d1 == _ON_PLANE and (not result or not np.array_equal(result[-1], prev)):
                    result.append(prev)
                result.append(cur)
            elif d1 != _ON_PLANE:
                result.append(cur)
        return poly if poly_in_plane else result

    @staticmethod
    def _intersect(plane, prev_point, current_point, axis):
        alpha = (current_point[axis] - plane[axis]) / (current_point[axis] - prev_point[axis])
        return alpha * prev_point + (1.0 - alpha) * current_point

    @staticmethod
    def _classify(point, plane, normal, axis) -> int:
        signed_dist = normal * (point[axis] - plane[axis])
        if signed_dist > _PLANE_EPS:
            return _IN_FRONT
        if signed_dist < -_PLANE_EPS:
            return _BEHIND
        return _ON_PLANE
