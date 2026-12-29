"""ACT-like and Diffusion-like policies on the shared L1 Observation/Action API.

Scope note: these are structurally faithful, stdlib-only minimal implementations
of the two mechanisms that matter for the A/B comparison:
  * ACT: action-chunk prediction (K steps) + CVAE latent conditioning;
  * Diffusion Policy: DDPM conditional noise prediction + iterative denoising.
They are NOT the full LeRobot Transformer/CNN implementations and use no
pretrained weights. For a production project, swap these classes for
`lerobot.policies.act` / `lerobot.policies.diffusion` using the same API seam.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from tiny_nn import MLP, mse_grad

OBS_DIM = 10
ACT_DIM = 5
ACT_SCALE = (0.008, 0.008, 0.006, 0.20, 1.0)  # dx, dy, dz, dyaw, grip_norm
ACT_LOSS_W = [5.0, 5.0, 2.0, 1.0, 0.5]        # prioritise millimetre-level XY correction
GRIP_MIN_N, GRIP_SPAN_N = 12.0, 10.0
GRIP_FINGER_OFFSET_Z = 0.020
CHUNK_K = 4
LATENT_DIM = 3
DIFF_T = 8


def encode_observation(obs) -> list[float]:
    # Temporal policies consume a 4-frame pose history (10 Hz RGB-D), reducing
    # i.i.d. pose noise by ~sqrt(4); V2 uses the single current frame.
    hist = obs.extras.get('pose_history') or [obs.estimated_pose]
    n = len(hist)
    x = sum(p[0][3] for p in hist) / n
    y = sum(p[1][3] for p in hist) / n
    z = sum(p[2][3] for p in hist) / n
    sy = sum(math.sin(math.atan2(p[1][0], p[0][0])) for p in hist) / n
    cy = sum(math.cos(math.atan2(p[1][0], p[0][0])) for p in hist) / n
    yaw = math.atan2(sy, cy)
    return [
        x, y, z,
        math.sin(yaw), math.cos(yaw),
        obs.perception_confidence, obs.occlusion_ratio, obs.depth_valid_ratio,
        obs.friction_estimate, min(obs.mass_estimate_kg / 0.30, 1.5),
    ]


def encode_action(grasp_pose: list[list[float]], yaw: float,
                  grip_force_n: float, est_pose: list[list[float]]) -> list[float]:
    dx = grasp_pose[0][3] - est_pose[0][3]
    dy = grasp_pose[1][3] - est_pose[1][3]
    dz = grasp_pose[2][3] - est_pose[2][3] - GRIP_FINGER_OFFSET_Z
    est_yaw = math.atan2(est_pose[1][0], est_pose[0][0])
    dyaw = math.atan2(math.sin(yaw - est_yaw), math.cos(yaw - est_yaw))
    grip_n = (max(GRIP_MIN_N, min(GRIP_MIN_N + GRIP_SPAN_N, grip_force_n))
              - GRIP_MIN_N) / GRIP_SPAN_N * 2.0 - 1.0
    return [dx / ACT_SCALE[0], dy / ACT_SCALE[1], dz / ACT_SCALE[2],
            dyaw / ACT_SCALE[3], grip_n]


def decode_action(obs, vec: list[float], grasp_id: str,
                  inference_s: float):
    from policy_api import Action
    from transforms import from_rpy_xyz

    dx = max(-2.5, min(2.5, vec[0])) * ACT_SCALE[0]
    dy = max(-2.5, min(2.5, vec[1])) * ACT_SCALE[1]
    dz = max(-2.5, min(2.5, vec[2])) * ACT_SCALE[2]
    dyaw = max(-2.0, min(2.0, vec[3])) * ACT_SCALE[3]
    g = max(-1.0, min(1.0, vec[4]))
    grip = GRIP_MIN_N + (g + 1.0) * 0.5 * GRIP_SPAN_N
    hist = obs.extras.get('pose_history') or [obs.estimated_pose]
    n = len(hist)
    bx = sum(p[0][3] for p in hist) / n
    by = sum(p[1][3] for p in hist) / n
    bz = sum(p[2][3] for p in hist) / n
    sy = sum(math.sin(math.atan2(p[1][0], p[0][0])) for p in hist) / n
    cy = sum(math.cos(math.atan2(p[1][0], p[0][0])) for p in hist) / n
    yaw = math.atan2(sy, cy) + dyaw
    pose = from_rpy_xyz(math.pi, 0.0, yaw,
                        bx + dx, by + dy, bz + dz + GRIP_FINGER_OFFSET_Z)
    return Action(
        grasp_pose=pose, grasp_id=grasp_id, grip_force_n=round(grip, 2),
        visual_servo=False, retries=0,
        metadata={'inference_time_s': round(inference_s, 6),
                  'policy_action': [round(v, 4) for v in vec]},
    )


class Standardizer:
    def __init__(self, samples: list[list[float]]) -> None:
        n = len(samples)
        d = len(samples[0])
        self.mean = [sum(s[i] for s in samples) / n for i in range(d)]
        # Floor std so near-constant features (e.g. z height) do not amplify
        # millimetre-scale perception noise into dominant network inputs.
        self.std = [max(0.01, math.sqrt(sum((s[i] - self.mean[i]) ** 2
                                            for s in samples) / n)) for i in range(d)]

    def apply(self, x: list[float]) -> list[float]:
        return [(x[i] - self.mean[i]) / self.std[i] for i in range(len(x))]


@dataclass
class Demo:
    obs: list[float]
    act: list[float]


class ActionChunkingPolicy:
    """ACT-like: K-step action chunk + CVAE latent, one forward pass at inference."""

    def __init__(self, seed: int = 7) -> None:
        self.name = 'act_tiny'
        self.seed = seed
        self.scaler = None
        self.decoder = MLP([OBS_DIM + LATENT_DIM, 24, 24, ACT_DIM * CHUNK_K], seed=seed)
        self.encoder = MLP([OBS_DIM + ACT_DIM, 16, 2 * LATENT_DIM], seed=seed + 1)

    def train(self, demos: list[Demo], epochs: int = 25, lr: float = 1e-3) -> list[float]:
        self.scaler = Standardizer([d.obs for d in demos])
        rng = random.Random(self.seed)
        losses = []
        step = 0
        for ep in range(epochs):
            rng.shuffle(demos)
            total = 0.0
            for d in demos:
                step += 1
                o = self.scaler.apply(d.obs)
                a = d.act
                enc_in = o + a
                stats = self.encoder.forward(enc_in)
                mu = stats[:LATENT_DIM]
                logvar = [max(-4.0, min(2.0, v)) for v in stats[LATENT_DIM:]]
                z = [mu[j] + math.exp(0.5 * logvar[j]) * rng.gauss(0, 1)
                     for j in range(LATENT_DIM)]
                # Latent dropout: match z=0 prior at inference. Encoder is kept
                # as a CVAE-style statistic head but detached from decoder
                # gradients so a tiny MLP decoder does not diverge on z drift.
                if rng.random() < 0.5:
                    z = [0.0] * LATENT_DIM
                dec_in = o + z
                pred = self.decoder.forward(dec_in)
                # Chunk targets: K steps around the expert action with tiny jitter
                targets = []
                for k in range(CHUNK_K):
                    jitter = 0.002 * (k - (CHUNK_K - 1) / 2)
                    for j in range(ACT_DIM):
                        targets.append(a[j] + (jitter if j == 0 else 0.0))
                w = ACT_LOSS_W * CHUNK_K
                loss, g = mse_grad(pred, targets, w)
                self.decoder.backward(g, lr, step)
                kl = 0.5 * sum(mu[j] ** 2 + math.exp(logvar[j]) - 1.0 - logvar[j]
                               for j in range(LATENT_DIM)) * 0.001
                ge = [0.0] * len(stats)
                for j in range(LATENT_DIM):
                    ge[j] = 0.001 * mu[j]
                    ge[LATENT_DIM + j] = 0.0005 * (math.exp(logvar[j]) - 1.0)
                self.encoder.backward(ge, lr * 0.01, step)
                total += loss + kl
            losses.append(round(total / max(1, len(demos)), 5))
        return losses

    def act(self, obs, inference_s: float = 0.025):
        o = self.scaler.apply(encode_observation(obs))
        z = [0.0] * LATENT_DIM
        chunk = self.decoder.forward(o + z)
        avg = [sum(chunk[k * ACT_DIM + j] for k in range(CHUNK_K)) / CHUNK_K
               for j in range(ACT_DIM)]
        return decode_action(obs, avg, 'act_chunk', inference_s)


class ConditionalDiffusionPolicy:
    """Diffusion Policy-like: DDPM a0-prediction + T-step iterative denoising."""

    def __init__(self, seed: int = 11) -> None:
        self.name = 'diffusion_tiny'
        self.seed = seed
        self.scaler = None
        self.eps_net = MLP([ACT_DIM + 1 + OBS_DIM, 32, 32, ACT_DIM], seed=seed)
        self.T = DIFF_T
        self.betas = [1e-4 + (0.020 - 1e-4) * t / (self.T - 1)
                      for t in range(self.T)]
        self.alphas = [1.0 - b for b in self.betas]
        self.alpha_bar = []
        acc = 1.0
        for a in self.alphas:
            acc *= a
            self.alpha_bar.append(acc)

    def train(self, demos: list[Demo], epochs: int = 25, lr: float = 1e-3) -> list[float]:
        self.scaler = Standardizer([d.obs for d in demos])
        rng = random.Random(self.seed)
        losses = []
        step = 0
        for ep in range(epochs):
            rng.shuffle(demos)
            total = 0.0
            for d in demos:
                step += 1
                o = self.scaler.apply(d.obs)
                a = d.act
                t = rng.randrange(self.T)
                sigma = 0.01 + 0.08 * t / (self.T - 1)
                noisy = [a[j] + sigma * rng.gauss(0, 1) for j in range(ACT_DIM)]
                pred_a0 = self.eps_net.forward(noisy + [t / self.T] + o)
                # a0-prediction / denoising score matching
                loss, g = mse_grad(pred_a0, a, ACT_LOSS_W)
                self.eps_net.backward(g, lr, step)
                total += loss
            losses.append(round(total / max(1, len(demos)), 5))
        return losses

    def act(self, obs, inference_s: float = 0.120):
        """DDIM-style deterministic iterative a0 refinement (T inference steps)."""
        o = self.scaler.apply(encode_observation(obs))
        a = [0.0] * ACT_DIM
        for t in range(self.T - 1, -1, -1):
            a0 = self.eps_net.forward(a + [t / self.T] + o)
            a = [a[j] + 0.65 * (a0[j] - a[j]) for j in range(ACT_DIM)]
        return decode_action(obs, a, 'diffusion_ddim', inference_s)


def build_demos(n_per_domain: int = 120, seed_base: int = 900000) -> list[Demo]:
    """Privileged-expert demonstrations from the exact same L1 simulator."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'l1_single_arm'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from sim import generate_episode  # noqa: E402
    from baseline import GeometricBaselinePolicy  # noqa: E402
    from policy_api import Observation  # noqa: E402
    from dataclasses import replace

    expert = GeometricBaselinePolicy('v2')
    demos: list[Demo] = []
    for d in ('N0', 'N1', 'N2', 'N3'):
        for i in range(n_per_domain):
            ep = generate_episode(seed_base + i, d)
            # Same-observation teacher: V2 decides under the same noisy
            # observation; student learns the deterministic mapping from the
            # 4-frame fused observation to the teacher's robust action.
            act = expert.act(ep.observation)
            yaw = math.atan2(act.grasp_pose[1][0], act.grasp_pose[0][0])
            demos.append(Demo(encode_observation(ep.observation),
                              encode_action(act.grasp_pose, yaw,
                                            act.grip_force_n, ep.est_pose)))
    return demos


def time_inference(policy, obs, repeats: int = 10) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        policy.act(obs, 0.0)
    return (time.perf_counter() - t0) / repeats
