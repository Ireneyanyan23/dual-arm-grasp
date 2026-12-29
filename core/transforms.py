"""Pure-stdlib 3D rigid transforms and hand-eye (AX=XB) calibration.

Pose convention: 4x4 homogeneous matrix (list of 4 rows), right-handed,
column vectors. Compatible with ROS 2 / TF2 semantics:
    T_parent_child maps a point expressed in `child` to `parent`.
"""

from __future__ import annotations

import math
from typing import Sequence

Pose = list[list[float]]
Vec3 = Sequence[float]


def identity4() -> Pose:
    return [[1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def matmul(a: Pose, b: Pose) -> Pose:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def matmul3(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
            ) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]


def compose_chain(*poses: Pose) -> Pose:
    """Compose T = p0 @ p1 @ ... @ pn."""
    out = identity4()
    for p in poses:
        out = matmul(out, p)
    return out


def translation(x: float, y: float, z: float) -> Pose:
    t = identity4()
    t[0][3], t[1][3], t[2][3] = x, y, z
    return t


def rx(angle: float) -> Pose:
    c, s = math.cos(angle), math.sin(angle)
    return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]


def ry(angle: float) -> Pose:
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]


def rz(angle: float) -> Pose:
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def from_rpy_xyz(roll: float, pitch: float, yaw: float,
                 x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Pose:
    """Intrinsic XYZ roll-pitch-yaw + translation, matching ROS tf2 semantics.

    T = Translation(x,y,z) @ Rz(yaw) @ Ry(pitch) @ Rx(roll), so the translation
    column is exactly (x, y, z) in the parent frame.
    """
    rot = matmul(matmul(rz(yaw), ry(pitch)), rx(roll))
    return matmul(translation(x, y, z), rot)


def rotation3(t: Pose) -> list[list[float]]:
    return [[t[i][j] for j in range(3)] for i in range(3)]


def inverse_pose(t: Pose) -> Pose:
    r = rotation3(t)
    rt = [[r[j][i] for j in range(3)] for i in range(3)]
    p = (t[0][3], t[1][3], t[2][3])
    inv_t = [-sum(rt[i][k] * p[k] for k in range(3)) for i in range(3)]
    out = identity4()
    for i in range(3):
        for j in range(3):
            out[i][j] = rt[i][j]
        out[i][3] = inv_t[i]
    return out


def transform_point(t: Pose, p: Vec3) -> tuple[float, float, float]:
    return tuple(sum(t[i][j] * p[j] for j in range(3)) + t[i][3]
                 for i in range(3))  # type: ignore[return-value]


def pose_error(a: Pose, b: Pose) -> tuple[float, float]:
    """Return (position error in meters, rotation error in degrees)."""
    dp = math.sqrt(sum((a[i][3] - b[i][3]) ** 2 for i in range(3)))
    rb = rotation3(b)
    rel = matmul3(rotation3(a), [[rb[j][i] for j in range(3)] for i in range(3)])
    trace = max(-1.0, min(3.0, rel[0][0] + rel[1][1] + rel[2][2]))
    angle = math.degrees(math.acos((trace - 1.0) / 2.0))
    return dp, angle


def quaternion_from_matrix(r: Sequence[Sequence[float]]) -> list[float]:
    """Shepperd's method, returns [w, x, y, z]."""
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (r[2][1] - r[1][2]) / s
        y = (r[0][2] - r[2][0]) / s
        z = (r[1][0] - r[0][1]) / s
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2])
        w = (r[2][1] - r[1][2]) / s
        x = 0.25 * s
        y = (r[0][1] + r[1][0]) / s
        z = (r[0][2] + r[2][0]) / s
    elif r[1][1] > r[2][2]:
        s = 2.0 * math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2])
        w = (r[0][2] - r[2][0]) / s
        x = (r[0][1] + r[1][0]) / s
        y = 0.25 * s
        z = (r[1][2] + r[2][1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1])
        w = (r[1][0] - r[0][1]) / s
        x = (r[0][2] + r[2][0]) / s
        y = (r[1][2] + r[2][1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / norm, x / norm, y / norm, z / norm]


def matrix_from_quaternion(q: Sequence[float]) -> list[list[float]]:
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def quaternion_left_matrix(q: Sequence[float]) -> list[list[float]]:
    """L(q) @ p = q * p (Hamilton product)."""
    w, x, y, z = q
    return [[w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w]]


def quaternion_right_matrix(q: Sequence[float]) -> list[list[float]]:
    """R(q) @ p = p * q (Hamilton product)."""
    w, x, y, z = q
    return [[w, -x, -y, -z],
            [x, w, z, -y],
            [y, -z, w, x],
            [z, y, -x, w]]


def _solve_linear_3(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a 3x3 system."""
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular system: check pose diversity in calibration")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(col + 1, 3):
            factor = aug[r][col] / aug[col][col]
            for c in range(col, 4):
                aug[r][c] -= factor * aug[col][c]
    x = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        x[r] = (aug[r][3] - sum(aug[r][c] * x[c] for c in range(r + 1, 3))) / aug[r][r]
    return x


def _jacobi_eigen_4(a: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Cyclic Jacobi eigendecomposition of a symmetric 4x4 matrix.

    Returns eigenvalues and a matrix whose columns are eigenvectors.
    """
    n = 4
    a_mat = [row[:] for row in a]
    v = identity4()
    for _ in range(100):
        off = math.sqrt(sum(a_mat[i][j] ** 2 for i in range(n)
                            for j in range(i + 1, n)))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q_idx in range(p + 1, n):
                if abs(a_mat[p][q_idx]) < 1e-16:
                    continue
                tau = (a_mat[q_idx][q_idx] - a_mat[p][p]) / (2.0 * a_mat[p][q_idx])
                t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + math.sqrt(tau * tau + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                app, aqq, apq = a_mat[p][p], a_mat[q_idx][q_idx], a_mat[p][q_idx]
                a_mat[p][p] = app - t * apq
                a_mat[q_idx][q_idx] = aqq + t * apq
                a_mat[p][q_idx] = a_mat[q_idx][p] = 0.0
                for k in range(n):
                    if k not in (p, q_idx):
                        akp, akq = a_mat[k][p], a_mat[k][q_idx]
                        a_mat[k][p] = a_mat[p][k] = c * akp - s * akq
                        a_mat[k][q_idx] = a_mat[q_idx][k] = s * akp + c * akq
                    v[k][p], v[k][q_idx] = (c * v[k][p] - s * v[k][q_idx],
                                            s * v[k][p] + c * v[k][q_idx])
    eigenvalues = [a_mat[i][i] for i in range(n)]
    return eigenvalues, v


def solve_ax_xb(a_poses: Sequence[Pose], b_poses: Sequence[Pose]) -> Pose:
    """Solve A_i @ X = X @ B_i for rigid transform X (eye-to-hand / eye-in-hand).

    Uses quaternion least-squares (Park-Martin style null-space formulation) for
    rotation followed by linear least squares for translation. Requires at least
    three robot/camera poses with non-degenerate relative rotations.
    """
    if len(a_poses) != len(b_poses) or len(a_poses) < 3:
        raise ValueError("Need at least 3 matched pose pairs")

    h = [[0.0] * 4 for _ in range(4)]
    for a_pose, b_pose in zip(a_poses, b_poses):
        qa = quaternion_from_matrix(rotation3(a_pose))
        qb = quaternion_from_matrix(rotation3(b_pose))
        delta = [[quaternion_left_matrix(qa)[i][j] - quaternion_right_matrix(qb)[i][j]
                  for j in range(4)] for i in range(4)]
        for i in range(4):
            for j in range(4):
                h[i][j] += sum(delta[k][i] * delta[k][j] for k in range(4))

    eigenvalues, eigenvectors = _jacobi_eigen_4(h)
    idx = min(range(4), key=lambda i: eigenvalues[i])
    qx = [eigenvectors[r][idx] for r in range(4)]
    norm = math.sqrt(sum(c * c for c in qx))
    qx = [c / norm for c in qx]
    r_x = matrix_from_quaternion(qx)

    # (R_Ai - I) t_x = R_X t_Bi - t_Ai
    ata = [[0.0] * 3 for _ in range(3)]
    atb = [0.0, 0.0, 0.0]
    for a_pose, b_pose in zip(a_poses, b_poses):
        ra = rotation3(a_pose)
        row = [[ra[i][j] - (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
        rhs = [sum(r_x[i][j] * b_pose[j][3] for j in range(3)) - a_pose[i][3]
               for i in range(3)]
        for i in range(3):
            atb[i] += sum(row[k][i] * rhs[k] for k in range(3))
            for j in range(3):
                ata[i][j] += sum(row[k][i] * row[k][j] for k in range(3))

    t_x = _solve_linear_3(ata, atb)
    out = identity4()
    for i in range(3):
        for j in range(3):
            out[i][j] = r_x[i][j]
        out[i][3] = t_x[i]
    return out


def hand_eye_to_base(t_base_cam: Pose, t_cam_object: Pose) -> Pose:
    """Convert a camera-frame object pose into the robot base frame."""
    return compose_chain(t_base_cam, t_cam_object)
