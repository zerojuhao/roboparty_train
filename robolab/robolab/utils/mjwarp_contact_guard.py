"""Backport of the upstream MuJoCo Warp EPA witness fix (google-deepmind/mujoco_warp#1771).

When EPA ends on a flat region of the Minkowski difference, for example a cylinder side or cap
resting on a box face, several coplanar polytope faces tie for closest and the selected face need
not contain the projection of the origin. MuJoCo Warp 3.12 then extrapolates that face's affine
coordinates outside the triangle: centimetres off for regular faces and unbounded for sliver faces
(newton-physics/newton#4573), which made the constraint Hessian ill-conditioned and the solver
non-finite. The fix keeps the stock result whenever the coordinates lie inside the selected face
and otherwise computes the witness on the face that the ray along the face normal exits through.

This is installed by the shared PUFO/parkour Newton manager as a process-local replacement of
``collision_gjk._epa_witness``; no site-package is modified. Delete this module once the installed
MuJoCo Warp contains the fix (its ``collision_gjk`` then defines ``EPA_WITNESS_TOL``).
"""

import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path
from typing import Tuple

import warp as wp
from mujoco_warp._src import collision_gjk
from mujoco_warp._src.collision_gjk import (
    Geom, Polytope, _get_face_verts, _is_face_deleted, _same_sign, _tri_affine_coord, support,
)
from mujoco_warp._src.types import GeomType

# Same module option as collision_gjk, whose kernels compile this function.
wp.set_module_options({"enable_backward": False})

_original_witness = None

GUARD_REVISION = "epa-witness-1771"
VALIDATED_VERSIONS = {
    "mujoco": "3.12.0", "mujoco-warp": "3.12.0",
    "warp-lang": "1.17.0", "newton": "1.6.1",
}
_SOURCE_HASHES = {
    "collision_gjk": "fe2741a492f4e108a776aeb64c67dacf518845b16087209a6b9edda6367affdb",
    "collision_convex": "9a030d1756b0c0cc6bc9df818011b0c44859bc45420cd37254df7087773bc85c",
}

EPA_WITNESS_TOL = 1e-3


def validate_compatibility():
    """Reject unvalidated dependencies before mutating their collision code."""
    from mujoco_warp._src import collision_convex

    actual = {name: version(name) for name in VALIDATED_VERSIONS}
    if actual != VALIDATED_VERSIONS:
        raise RuntimeError(
            f"Contact guard {GUARD_REVISION}: unvalidated physics dependencies {actual}; "
            f"expected {VALIDATED_VERSIONS}. Use requirements-physics.txt or validate the upgrade first."
        )
    for module in (collision_gjk, collision_convex):
        name = module.__name__.rsplit(".", 1)[-1]
        digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if digest != _SOURCE_HASHES[name]:
            raise RuntimeError(f"Contact guard: unvalidated {name} source; rerun collision regressions before upgrading.")
    function = getattr(getattr(collision_gjk, "_epa_witness", None), "func", None)
    expected = ("pt", "geom1", "geom2", "geomtype1", "geomtype2", "face_idx")
    if function is None or tuple(inspect.signature(function).parameters) != expected:
        raise RuntimeError("Contact guard: incompatible interface _epa_witness")
    return actual


@wp.func
def _epa_witness(
    pt: Polytope, geom1: Geom, geom2: Geom, geomtype1: int, geomtype2: int, face_idx: int
) -> Tuple[wp.vec3, wp.vec3, float]:
    """MuJoCo Warp 3.12.0 ``_epa_witness`` with the containing-face search of #1771 (Apache-2.0)."""
    face = _get_face_verts(pt.face[face_idx])
    # compute affine coordinates for witness points on plane defined by face
    v1 = pt.vert[2 * face[0]] - pt.vert[2 * face[0] + 1]
    v2 = pt.vert[2 * face[1]] - pt.vert[2 * face[1] + 1]
    v3 = pt.vert[2 * face[2]] - pt.vert[2 * face[2] + 1]

    n = pt.face_pr[face_idx]
    coordinates = _tri_affine_coord(v1, v2, v3, n)

    # coplanar faces tie for closest, so the selected face may not contain the witness; extrapolating
    # outside it is inaccurate and unbounded for sliver faces, so use the face the ray along n exits
    if wp.min(coordinates) < -EPA_WITNESS_TOL:
        for i in range(pt.nface):
            if i == face_idx:
                continue
            fi = pt.face[i]
            if _is_face_deleted(fi):
                continue
            face_i = _get_face_verts(fi)
            u1 = pt.vert[2 * face_i[0]] - pt.vert[2 * face_i[0] + 1]
            u2 = pt.vert[2 * face_i[1]] - pt.vert[2 * face_i[1] + 1]
            u3 = pt.vert[2 * face_i[2]] - pt.vert[2 * face_i[2] + 1]
            u2_x_u3 = wp.cross(u2, u3)
            c = wp.vec3(wp.dot(u2_x_u3, n), wp.dot(wp.cross(u3, u1), n), wp.dot(wp.cross(u1, u2), n))
            s = c[0] + c[1] + c[2]
            # skip faces parallel to n or hit behind the origin
            if not _same_sign(wp.dot(u1, u2_x_u3), s):
                continue
            coord_i = c / s
            if wp.min(coord_i) >= -EPA_WITNESS_TOL:
                face = face_i
                coordinates = coord_i
                break

    l1 = coordinates[0]
    l2 = coordinates[1]
    l3 = coordinates[2]

    # face on geom 2
    v1 = pt.vert[2 * face[0] + 1]
    v2 = pt.vert[2 * face[1] + 1]
    v3 = pt.vert[2 * face[2] + 1]
    x2 = wp.vec3()
    x2[0] = v1[0] * l1 + v2[0] * l2 + v3[0] * l3
    x2[1] = v1[1] * l1 + v2[1] * l2 + v3[1] * l3
    x2[2] = v1[2] * l1 + v2[2] * l2 + v3[2] * l3

    # correct witness points for hfield geoms
    i1 = pt.vert_index[2 * face[0]]
    i2 = pt.vert_index[2 * face[1]]
    i3 = pt.vert_index[2 * face[2]]
    if geomtype1 == GeomType.HFIELD and (i1 != i2 or i1 != i3):
        # TODO(kbayes): Fix case where geom2 is near bottom of height field or "extreme" prism heights
        n = wp.vec3(0.0, 0.0, 1.0)

        # height field prism vertices
        a = geom1.hfprism[3]
        b = geom1.hfprism[4]
        c = geom1.hfprism[5]

        # TODO(kbayes): Support cases where geom2 is larger than the height field
        if geomtype2 == GeomType.CAPSULE or geomtype2 == GeomType.SPHERE:
            radius = geom2.size[0]
            margin = geom2.margin
            geom2.margin = 0.0
            geom2.size = wp.vec3(0.0, geom2.size[1], geom2.size[2])
            sp = support(geom2, geomtype2, x2)
            x2 = sp.point - (0.5 * margin + radius) * n
            geom2.size[0] = radius
            geom2.margin = margin
        else:
            x2 = wp.normalize(x2)
            sp = support(geom2, geomtype2, x2)
            x2 = sp.point

        coordinates2 = _tri_affine_coord(a, b, c, x2)
        if coordinates2[0] > 0.0 and coordinates2[1] > 0.0 and coordinates2[2] > 0.0:
            x1 = coordinates2[0] * a + coordinates2[1] * b + coordinates2[2] * c
        else:
            p = c
            p = wp.where(coordinates2[1] > 0, b, p)
            p = wp.where(coordinates2[0] > 0, a, p)
            x1 = x2 - wp.dot(x2 - p, n) * n
        return x1, x2, -wp.norm_l2(x1 - x2)

    # face on geom 1
    v1 = pt.vert[2 * face[0]]
    v2 = pt.vert[2 * face[1]]
    v3 = pt.vert[2 * face[2]]
    x1 = wp.vec3()
    x1[0] = v1[0] * l1 + v2[0] * l2 + v3[0] * l3
    x1[1] = v1[1] * l1 + v2[1] * l2 + v3[1] * l3
    x1[2] = v1[2] * l1 + v2[2] * l2 + v3[2] * l3

    return x1, x2, -wp.sqrt(pt.face_norm2[face_idx])


def install():
    """Install the fixed witness function and return the original one."""
    global _original_witness

    if _original_witness is None:
        actual = validate_compatibility()
        _original_witness = collision_gjk._epa_witness
        collision_gjk._epa_witness = _epa_witness
        print(f"[CONTACT_GUARD] enabled {GUARD_REVISION}, dependencies={actual}", flush=True)
    elif collision_gjk._epa_witness is not _epa_witness:
        raise RuntimeError("Contact guard was replaced while active; refusing unprotected physics")
    return _original_witness


def restore():
    """Restore the original function after the solver has been destroyed."""
    global _original_witness
    if _original_witness is None:
        return
    if collision_gjk._epa_witness is _epa_witness:
        collision_gjk._epa_witness = _original_witness
    _original_witness = None
