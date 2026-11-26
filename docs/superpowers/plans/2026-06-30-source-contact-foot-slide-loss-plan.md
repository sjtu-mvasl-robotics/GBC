# Source-Contact Foot Slide Loss Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a training loss that penalizes target robot sole sliding only during source SMPL-H velocity-contact intervals, and make train/eval metrics match the offline source-contact metric.

**Architecture:** Keep contact labels outside the model input by default. Load original AMASS betas in the dataset, compute source SMPL-H foot world positions in the trainer, derive velocity-only contact labels from those source feet, and use interval-gated target robot sole velocity loss. Reuse the existing `RobotFootSurfaceLoss` and offline metric semantics so trainer metrics and rendered offline metrics measure the same thing.

**Tech Stack:** PyTorch, `human_body_prior.BodyModel`, existing GBC retargeting trainer, `RobotFootSurfaceLoss`, pytest.

---

## File Structure

- Modify `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/amass_sequence10_dataset.py`
  - Add per-file original AMASS `betas` loading.
  - Include `source_betas` in every training batch.
- Modify `GBC/GBC/utils/data_preparation/retarget_physics_losses.py`
  - Replace frame-gated foot slide with interval-gated velocity loss.
  - Add a speed tolerance for robust squared-hinge slide loss.
- Modify `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/retarget_loss_utils.py`
  - Thread `foot_slide_speed_tol` into `physical_foot_losses` and `RobotFootSurfaceLoss`.
  - Make robot surface slide loss use the shared interval-gated helper.
- Modify `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py`
  - Add source SMPL-H foot/contact helpers.
  - Add CLI flags `--physics-contact-source` and `--foot-slide-speed-tol`.
  - Use source contact for train and eval physical losses when requested.
- Add tests in:
  - `GBC/tests/test_amass_source_betas_dataset.py`
  - `GBC/tests/test_retarget_physics_losses.py`
  - `GBC/tests/test_source_contact_physics.py`

---

### Task 1: Carry Original AMASS Betas Through The Dataset

**Files:**
- Modify: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/amass_sequence10_dataset.py`
- Test: `GBC/tests/test_amass_source_betas_dataset.py`

- [ ] **Step 1: Add a failing dataset test**

Create `GBC/tests/test_amass_source_betas_dataset.py`:

```python
from pathlib import Path

import numpy as np

from GBC_MUJICA.data_preparation.gbc_retargeting.amass_sequence10_dataset import (
    AMASSSequence10Dataset,
)


def test_dataset_returns_original_source_betas(tmp_path: Path):
    motion_dir = tmp_path / "Subject" / "Seq"
    motion_dir.mkdir(parents=True)
    motion_path = motion_dir / "walk_poses.npz"
    poses = np.zeros((8, 156), dtype=np.float32)
    trans = np.zeros((8, 3), dtype=np.float32)
    betas = np.linspace(0.1, 1.6, 16, dtype=np.float32)
    np.savez(
        motion_path,
        poses=poses,
        trans=trans,
        betas=betas,
        mocap_framerate=np.array(20.0, dtype=np.float32),
    )

    dataset = AMASSSequence10Dataset(
        dataset_path=str(tmp_path),
        window=4,
        stride=4,
        target_fps=20.0,
        min_frames=4,
        cache_size=2,
    )

    sample = dataset[0]
    assert "source_betas" in sample
    assert tuple(sample["source_betas"].shape) == (16,)
    np.testing.assert_allclose(sample["source_betas"].numpy(), betas)
```

- [ ] **Step 2: Run the failing test**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_amass_source_betas_dataset.py
```

Expected: fail because `source_betas` is missing from the sample.

- [ ] **Step 3: Implement beta loading**

In `amass_sequence10_dataset.py`, change `_load_file` to return betas:

```python
def _load_file(self, file_info: AMASSFileInfo) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if self.cache_size > 0 and file_info.path in self._cache:
        value = self._cache.pop(file_info.path)
        self._cache[file_info.path] = value
        return value
    with np.load(file_info.path) as data:
        poses = data["poses"][:, :66].astype(np.float32, copy=True)
        if "trans" in data.files:
            trans = data["trans"].astype(np.float32, copy=True)
        else:
            trans = np.zeros((poses.shape[0], 3), dtype=np.float32)
        if "betas" in data.files:
            source_betas = np.asarray(data["betas"], dtype=np.float32).reshape(-1)[:16]
            if source_betas.shape[0] < 16:
                source_betas = np.pad(source_betas, (0, 16 - source_betas.shape[0]))
        else:
            source_betas = np.zeros(16, dtype=np.float32)
        source_fps = file_info.source_fps or read_source_fps(data)
    poses, trans = resample_motion_arrays(poses, trans, source_fps=source_fps, target_fps=self.target_fps)
    if self.cache_size > 0:
        self._cache[file_info.path] = (poses, trans, source_betas)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
    return poses, trans, source_betas
```

Update `__getitem__`:

```python
poses, trans, source_betas = self._load_file(file_info)
sample = {
    "poses": torch.from_numpy(poses[record.start:end].copy()),
    "trans": torch.from_numpy(trans[record.start:end].copy()),
    "source_betas": torch.from_numpy(source_betas.copy()),
    "file_index": torch.tensor(record.file_index, dtype=torch.long),
    "start": torch.tensor(record.start, dtype=torch.long),
    "target_fps": torch.tensor(self.target_fps, dtype=torch.float32),
    "source_fps": torch.tensor(float(file_info.source_fps), dtype=torch.float32),
}
```

Update the `_cache` type annotation if present so it accepts `(poses, trans, source_betas)`.

- [ ] **Step 4: Run dataset and existing loader tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_amass_source_betas_dataset.py
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC add tests/test_amass_source_betas_dataset.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC commit -m "feat: carry source AMASS betas in sequence dataset"
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA add GBC_MUJICA/data_preparation/gbc_retargeting/amass_sequence10_dataset.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA commit -m "feat: carry source AMASS betas in sequence dataset"
```

---

### Task 2: Make Foot Slide Loss Interval-Gated

**Files:**
- Modify: `GBC/GBC/utils/data_preparation/retarget_physics_losses.py`
- Modify: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/retarget_loss_utils.py`
- Test: `GBC/tests/test_retarget_physics_losses.py`

- [ ] **Step 1: Add failing interval-mask tests**

Append to `GBC/tests/test_retarget_physics_losses.py`:

```python
    def test_foot_sliding_loss_ignores_swing_to_stance_landing_interval(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.10]],
                    [[0.50, 0.00, 0.02]],
                    [[0.50, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.tensor([[[0], [1], [1]]], dtype=torch.bool)

        loss = foot_sliding_loss(foot_positions, feet_contact, fps=20.0)
        loss.backward()

        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(foot_positions.grad.abs().sum().item(), 0.0)

    def test_foot_sliding_loss_penalizes_planted_interval_motion_above_tolerance(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02]],
                    [[0.02, 0.00, 0.02]],
                    [[0.04, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        feet_contact = torch.ones(1, 3, 1, dtype=torch.bool)

        loss = foot_sliding_loss(
            foot_positions,
            feet_contact,
            fps=20.0,
            speed_tolerance=0.10,
        )
        loss.backward()

        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(foot_positions.grad.abs().sum().item(), 0.0)

    def test_foot_sliding_loss_uses_soft_contact_interval_weights(self):
        foot_positions = torch.tensor(
            [
                [
                    [[0.00, 0.00, 0.02]],
                    [[0.02, 0.00, 0.02]],
                    [[0.04, 0.00, 0.02]],
                ]
            ],
            dtype=torch.float32,
        )
        soft = torch.tensor([[[0.0], [0.5], [1.0]]], dtype=torch.float32)

        per_interval = foot_sliding_loss(
            foot_positions,
            soft,
            fps=20.0,
            reduction="none",
        )

        self.assertEqual(tuple(per_interval.shape), (1, 2, 1))
        self.assertEqual(per_interval[0, 0, 0].item(), 0.0)
        self.assertGreater(per_interval[0, 1, 0].item(), 0.0)
```

- [ ] **Step 2: Run the failing tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_retarget_physics_losses.py::RetargetPhysicsLossTest::test_foot_sliding_loss_ignores_swing_to_stance_landing_interval \
  GBC/tests/test_retarget_physics_losses.py::RetargetPhysicsLossTest::test_foot_sliding_loss_penalizes_planted_interval_motion_above_tolerance \
  GBC/tests/test_retarget_physics_losses.py::RetargetPhysicsLossTest::test_foot_sliding_loss_uses_soft_contact_interval_weights
```

Expected: the landing-interval test fails with the current frame-gated implementation.

- [ ] **Step 3: Implement interval-gated helper**

In `GBC/GBC/utils/data_preparation/retarget_physics_losses.py`, add:

```python
def contact_interval_weights(feet_contact: torch.Tensor) -> torch.Tensor:
    """Return contact weights for velocity intervals t-1 -> t."""
    contact = feet_contact.squeeze(-1) if feet_contact.dim() == 4 and feet_contact.shape[-1] == 1 else feet_contact
    if contact.dim() != 3:
        raise ValueError(f"feet_contact must have shape (B, T, F), got {tuple(feet_contact.shape)}")
    if contact.shape[1] < 2:
        return contact[:, :0].to(dtype=torch.float32)
    if contact.dtype == torch.bool:
        return (contact[:, :-1] & contact[:, 1:]).to(dtype=torch.float32)
    contact = contact.float().clamp(0.0, 1.0)
    return contact[:, :-1] * contact[:, 1:]
```

Replace `foot_sliding_loss` with:

```python
def foot_sliding_loss(
    foot_positions: torch.Tensor,
    feet_contact: torch.Tensor,
    fps: float = 50.0,
    xy_only: bool = True,
    speed_tolerance: float = 0.0,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Penalize target foot velocity during source-planted intervals."""
    if foot_positions.dim() != 4 or foot_positions.shape[-1] < 2:
        raise ValueError(
            f"foot_positions must have shape (B, T, F, 2+), got {tuple(foot_positions.shape)}"
        )
    if foot_positions.shape[1] < 2:
        return foot_positions.sum() * 0.0
    delta = foot_positions[:, 1:] - foot_positions[:, :-1]
    if xy_only:
        delta = delta[..., :2]
    speed = torch.linalg.norm(delta, dim=-1) * float(fps)
    excess = torch.relu(speed - float(speed_tolerance))
    interval_weight = contact_interval_weights(feet_contact).to(device=foot_positions.device, dtype=foot_positions.dtype)
    if interval_weight.shape != speed.shape:
        raise ValueError(f"interval contact shape {tuple(interval_weight.shape)} must match speed {tuple(speed.shape)}")
    value = excess.square()
    if reduction == "none":
        return value * interval_weight
    if reduction == "sum":
        return (value * interval_weight).sum()
    if reduction != "mean":
        raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")
    return (value * interval_weight).sum() / interval_weight.sum().clamp_min(1.0)
```

Keep `finite_difference_velocity` unchanged because other code may use frame velocities.

- [ ] **Step 4: Thread speed tolerance through wrapper losses**

In `retarget_physics_loss`, call:

```python
losses["foot_slide"] = foot_sliding_loss(
    foot_positions,
    feet_contact,
    fps=config.fps,
    speed_tolerance=0.0,
)
```

In `GBC_MUJICA/.../retarget_loss_utils.py`, change `physical_foot_losses` signature:

```python
def physical_foot_losses(
    foot_positions: torch.Tensor,
    contact: torch.Tensor,
    fps: float,
    foot_ground_offset: float = 0.0,
    contact_clearance: float = 0.03,
    foot_slide_speed_tol: float = 0.0,
) -> dict[str, torch.Tensor]:
    return {
        "foot_slide": foot_sliding_loss(
            foot_positions,
            contact,
            fps=fps,
            speed_tolerance=foot_slide_speed_tol,
        ),
        ...
    }
```

In `RobotFootSurfaceLoss.forward`, replace the manual center velocity block with:

```python
centers = surface[..., :2].mean(dim=3)
foot_slide = foot_sliding_loss(
    centers,
    contact,
    fps=fps,
    speed_tolerance=foot_slide_speed_tol,
)
```

Add `foot_slide_speed_tol: float = 0.0` to the `RobotFootSurfaceLoss.forward` signature.

- [ ] **Step 5: Run physics tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_retarget_physics_losses.py GBC/tests/test_retarget_metrics.py
```

Expected: pass.

- [ ] **Step 6: Commit**

```bash
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC add GBC/utils/data_preparation/retarget_physics_losses.py tests/test_retarget_physics_losses.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC commit -m "fix: gate foot slide loss by planted intervals"
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA add GBC_MUJICA/data_preparation/gbc_retargeting/retarget_loss_utils.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA commit -m "fix: gate foot slide loss by planted intervals"
```

---

### Task 3: Compute Source SMPL-H Velocity Contact In The Trainer

**Files:**
- Modify: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py`
- Test: `GBC/tests/test_source_contact_physics.py`

- [ ] **Step 1: Add source contact helper tests**

Create `GBC/tests/test_source_contact_physics.py`:

```python
import torch

from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import (
    contact_from_source_feet,
)


def test_contact_from_source_feet_uses_velocity_not_height():
    feet = torch.zeros(1, 5, 2, 3)
    feet[:, :, 0, 2] = torch.linspace(0.5, 1.0, 5)
    feet[:, :, 1, 0] = torch.linspace(0.0, 1.0, 5)

    contact = contact_from_source_feet(
        feet,
        fps=20.0,
        speed_threshold=0.20,
        soft=False,
    )

    assert tuple(contact.shape) == (1, 5, 2)
    assert contact[0, :, 0].tolist() == [False, True, True, True, True]
    assert contact[0, :, 1].tolist() == [False, False, False, False, False]


def test_contact_from_source_feet_soft_is_in_unit_interval():
    feet = torch.zeros(1, 4, 1, 3)
    contact = contact_from_source_feet(
        feet,
        fps=20.0,
        speed_threshold=0.20,
        speed_band=0.10,
        soft=True,
    )

    assert contact.dtype == torch.float32
    assert torch.all(contact >= 0.0)
    assert torch.all(contact <= 1.0)
    assert contact[0, 1:, 0].min().item() > 0.5
```

- [ ] **Step 2: Run the failing helper tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_source_contact_physics.py
```

Expected: fail because `contact_from_source_feet` is missing.

- [ ] **Step 3: Add trainer contact helpers**

In `train_graph_latent.py`, import the shared contact functions:

```python
from GBC.utils.base.math_utils import (
    foot_velocity_contact_mask,
    foot_velocity_contact_probability,
)
```

Add near `_contact_fn`:

```python
SOURCE_SMPLH_FOOT_INDICES = (10, 11)


def contact_from_source_feet(
    source_feet_w: torch.Tensor,
    fps: float,
    speed_threshold: float = 0.20,
    speed_band: float = 0.10,
    soft: bool = False,
) -> torch.Tensor:
    if soft:
        return foot_velocity_contact_probability(
            source_feet_w,
            fps=fps,
            speed_threshold=speed_threshold,
            speed_band=speed_band,
            xy_only=True,
        )
    return foot_velocity_contact_mask(
        source_feet_w,
        fps=fps,
        speed_threshold=speed_threshold,
        xy_only=True,
    )
```

Add a BodyModel FK helper:

```python
def compute_source_smplh_feet(
    body_model: BodyModel,
    poses: torch.Tensor,
    trans: torch.Tensor,
    source_betas: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    batch_size, window, _ = poses.shape
    betas = source_betas.to(device=device, dtype=poses.dtype)
    if betas.ndim != 2:
        raise ValueError(f"source_betas must have shape (B, 16), got {tuple(source_betas.shape)}")
    betas = betas[:, None, :].expand(batch_size, window, -1).reshape(batch_size * window, -1).contiguous()
    hand = poses.new_zeros(batch_size * window, 90)
    with torch.no_grad():
        out = body_model(
            root_orient=poses[..., :3].reshape(batch_size * window, 3),
            pose_body=poses[..., 3:66].reshape(batch_size * window, 63),
            pose_hand=hand,
            betas=betas,
            trans=trans.reshape(batch_size * window, 3),
        )
    feet = out.Jtr[:, list(SOURCE_SMPLH_FOOT_INDICES), :3]
    return feet.reshape(batch_size, window, 2, 3).to(dtype=poses.dtype)
```

Add a selector:

```python
def physics_contact_labels(
    args: argparse.Namespace,
    body_model: BodyModel,
    poses: torch.Tensor,
    trans: torch.Tensor,
    gt: torch.Tensor,
    foot_joint_idx: list[int],
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    source = str(getattr(args, "physics_contact_source", "target_fit"))
    if source == "target_fit":
        return _contact_fn(args)(gt[..., foot_joint_idx, :], fps=float(args.fps))
    if source != "source_smplh":
        raise ValueError(f"unknown physics_contact_source {source!r}")
    if "source_betas" not in batch:
        raise RuntimeError("physics_contact_source=source_smplh requires batch['source_betas']")
    source_feet = compute_source_smplh_feet(
        body_model,
        poses,
        trans,
        batch["source_betas"],
        device,
    )
    return contact_from_source_feet(
        source_feet,
        fps=float(args.fps),
        speed_threshold=float(getattr(args, "source_contact_speed_threshold", 0.20)),
        speed_band=float(getattr(args, "source_contact_speed_band", 0.10)),
        soft=bool(getattr(args, "soft_contact", False)),
    )
```

- [ ] **Step 4: Run helper tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_source_contact_physics.py
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC add tests/test_source_contact_physics.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC commit -m "feat: derive physics contact from source smplh velocity"
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA add GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA commit -m "feat: derive physics contact from source smplh velocity"
```

---

### Task 4: Wire Source Contact And Slide Tolerance Into Train/Eval Losses

**Files:**
- Modify: `GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py`
- Test: `GBC/tests/test_source_contact_physics.py`

- [ ] **Step 1: Add argument parsing test**

Append to `GBC/tests/test_source_contact_physics.py`:

```python
from GBC_MUJICA.data_preparation.gbc_retargeting.train_graph_latent import build_arg_parser


def test_arg_parser_exposes_source_contact_physics_flags():
    args = build_arg_parser().parse_args(
        [
            "--physics-contact-source",
            "source_smplh",
            "--source-contact-speed-threshold",
            "0.15",
            "--source-contact-speed-band",
            "0.05",
            "--foot-slide-speed-tol",
            "0.03",
        ]
    )

    assert args.physics_contact_source == "source_smplh"
    assert args.source_contact_speed_threshold == 0.15
    assert args.source_contact_speed_band == 0.05
    assert args.foot_slide_speed_tol == 0.03
```

- [ ] **Step 2: Run the failing parser test**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_source_contact_physics.py::test_arg_parser_exposes_source_contact_physics_flags
```

Expected: fail because the flags do not exist.

- [ ] **Step 3: Add CLI flags**

In `build_arg_parser`, near the existing physical loss flags, add:

```python
    parser.add_argument(
        "--physics-contact-source",
        choices=("target_fit", "source_smplh"),
        default="target_fit",
        help=(
            "Contact labels used by physical foot losses. target_fit preserves the "
            "old behavior. source_smplh uses original AMASS SMPL-H foot velocity "
            "and should be used for corrected morphology/height experiments."
        ),
    )
    parser.add_argument("--source-contact-speed-threshold", type=float, default=0.20)
    parser.add_argument("--source-contact-speed-band", type=float, default=0.10)
    parser.add_argument(
        "--foot-slide-speed-tol",
        type=float,
        default=0.0,
        help="Dead-zone in m/s for foot slide velocity before squared-hinge penalty.",
    )
```

- [ ] **Step 4: Replace physical loss contact in `compute_losses`**

Replace:

```python
contact = _contact_fn(args)(gt[..., foot_joint_idx, :], fps=float(args.fps))
```

with:

```python
contact = physics_contact_labels(
    args,
    body_model,
    poses,
    trans,
    gt,
    foot_joint_idx,
    batch,
    device,
)
```

Pass the speed tolerance into both branches:

```python
physics = robot_foot_surface_loss(
    actions,
    contact,
    fps=float(args.fps),
    root_height=output["root_height"],
    contact_clearance=args.contact_clearance,
    foot_slide_speed_tol=float(args.foot_slide_speed_tol),
)
```

```python
physics = physical_foot_losses(
    pred[..., foot_joint_idx, :],
    contact,
    fps=float(args.fps),
    foot_ground_offset=foot_ground_offset,
    contact_clearance=args.contact_clearance,
    foot_slide_speed_tol=float(args.foot_slide_speed_tol),
)
```

Apply the same change to `latent_physics`.

- [ ] **Step 5: Replace physical loss contact in `evaluate`**

Replace the eval contact line with:

```python
contact = physics_contact_labels(
    args,
    body_model,
    poses,
    trans,
    gt,
    foot_joint_idx,
    batch,
    device,
)
```

Pass `foot_slide_speed_tol=float(args.foot_slide_speed_tol)` into `robot_foot_surface_loss` and `physical_foot_losses` in the eval path.

Add these metrics to the eval return dict:

```python
"physics_contact_source": str(getattr(args, "physics_contact_source", "target_fit")),
"source_contact_fraction": float(contact.detach().float().mean().item()),
"foot_slide_speed_tol": float(getattr(args, "foot_slide_speed_tol", 0.0)),
```

If the eval dict currently only stores numeric values, log `physics_contact_source_is_source_smplh` as `1.0` for `source_smplh` and `0.0` for `target_fit`.

- [ ] **Step 6: Run parser and smoke tests**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_source_contact_physics.py GBC/tests/test_retarget_physics_losses.py
```

Expected: pass.

- [ ] **Step 7: Commit**

```bash
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC add tests/test_source_contact_physics.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC commit -m "feat: wire source contact into graph latent physics losses"
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA add GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC_MUJICA commit -m "feat: wire source contact into graph latent physics losses"
```

---

### Task 5: Add A Small Overfit Verification Run

**Files:**
- No source file changes.
- Outputs under `/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630`.

- [ ] **Step 1: Run a one-epoch smoke train with source contact enabled**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  CUDA_VISIBLE_DEVICES=0 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python \
  GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py \
  --cfg /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/unitree_g1_contact_overfit.yaml \
  --save-dir /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_source_contact_smoke \
  --model-arch motion_latent \
  --latent-architecture structured \
  --output-mode latent \
  --unified-human-decoder \
  --root-feature-mode abs_z \
  --encoder-beta-source zero \
  --morph-fit-graph smplh \
  --morph-fit-graph-layers 1 \
  --root-height-source learned_fit_graph \
  --fit-stand-height-weight 1.0 \
  --physics-contact-source source_smplh \
  --source-contact-speed-threshold 0.20 \
  --source-contact-speed-band 0.10 \
  --foot-slide-speed-tol 0.03 \
  --latent-foot-slide-weight 1.0 \
  --latent-contact-height-weight 10.0 \
  --latent-ground-penetration-weight 10.0 \
  --reference-actions-dir /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/reference_actions \
  --require-reference-actions \
  --epochs 1 \
  --max-files 2 \
  --windows-per-file 2 \
  --batch-size 2 \
  --num-workers 0 \
  --val-batches 1 \
  --device cuda:0
```

Expected:

- process exits 0;
- `metrics.jsonl` contains `source_contact_fraction`;
- `physics_contact_source_is_source_smplh` is `1.0` if numeric logging is used.

- [ ] **Step 2: Run focused tests after the smoke**

Run:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python -m pytest -q \
  GBC/tests/test_amass_source_betas_dataset.py \
  GBC/tests/test_source_contact_physics.py \
  GBC/tests/test_retarget_physics_losses.py \
  GBC/tests/test_offline_contact_metrics.py \
  GBC/tests/test_render_compare_fit_graph.py
```

Expected: pass.

- [ ] **Step 3: Run a small overfit train for comparison**

Use the same A2 setup as the previous corrected experiment, with source contact enabled:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  CUDA_VISIBLE_DEVICES=0 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python \
  GBC_MUJICA/GBC_MUJICA/data_preparation/gbc_retargeting/train_graph_latent.py \
  --cfg /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/unitree_g1_contact_overfit.yaml \
  --save-dir /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a3_source_contact_slide \
  --model-arch motion_latent \
  --latent-architecture structured \
  --output-mode latent \
  --unified-human-decoder \
  --root-feature-mode abs_z \
  --encoder-beta-source zero \
  --morph-fit-graph smplh \
  --morph-fit-graph-layers 1 \
  --root-height-source learned_fit_graph \
  --fit-stand-height-weight 1.0 \
  --physics-contact-source source_smplh \
  --source-contact-speed-threshold 0.20 \
  --source-contact-speed-band 0.10 \
  --foot-slide-speed-tol 0.03 \
  --latent-foot-slide-weight 5.0 \
  --latent-contact-height-weight 10.0 \
  --latent-ground-penetration-weight 10.0 \
  --reference-actions-dir /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/reference_actions \
  --require-reference-actions \
  --epochs 8 \
  --max-files 4 \
  --windows-per-file 6 \
  --batch-size 4 \
  --num-workers 0 \
  --val-batches 2 \
  --device cuda:0
```

Expected acceptance for this first pass:

- train and val complete without nonfinite grad skips dominating logs;
- offline `foot_slide_mean_mps` improves relative to A2 final `0.623553`;
- `contact_height_mean_abs_m` does not regress above A1 final `0.054676`;
- render does not show obvious whole-body floating/sinking.

- [ ] **Step 4: Export model-root pkl and render**

Use the final checkpoint if present, otherwise the newest best checkpoint:

```bash
PATH=/root/.local/bin:$PATH rtk proxy bash -lc '
CKPT=$(
  ls -1 /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a3_source_contact_slide/models/*final*.pt 2>/dev/null \
  || ls -1t /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/train_g1_a3_source_contact_slide/models/*best*.pt
)
CKPT=$(printf "%s\n" "$CKPT" | tail -1)
test -f "$CKPT"
env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  CUDA_VISIBLE_DEVICES=0 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python \
  GBC/scripts/data_preparation/render_compare_to_gmr.py \
  --ckpt "$CKPT" \
  --cfg /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/unitree_g1_contact_overfit.yaml \
  --gmr-pkl /cpfs/user/yaoyifei/datasets/amass_gmr_convert/gmr_exports/TotalCapture/s3/walking1_poses.pkl \
  --out-dir /cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_source_contact_slide/A3_final_160 \
  --device cuda:0 \
  --window 60 \
  --stride 30 \
  --max-frames 160 \
  --fps-target 20 \
  --use-model-root-xyz
'
```

- [ ] **Step 5: Compute offline source-contact metrics**

Run this command to compute A3 metrics with the same source-contact contract as A1/A2:

```bash
PATH=/root/.local/bin:$PATH rtk proxy env \
  PYTHONPATH=/cpfs/user/yaoyifei/codespace/gbc/GBC:/cpfs/user/yaoyifei/codespace/gbc/GBC_MUJICA \
  CUDA_VISIBLE_DEVICES=0 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  /cpfs/user/yaoyifei/miniconda3/envs/GBC/bin/python - <<'PY'
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as R
from human_body_prior.body_model.body_model import BodyModel

from GBC.utils.base.base_fk import RobotKinematics
from GBC.utils.data_preparation.offline_contact_metrics import compute_contact_surface_metric_report

CFG = Path("/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/unitree_g1_contact_overfit.yaml")
OUT = Path("/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/offline_eval_source_contact_slide")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
FOOT_OFFSETS = {
    "toe": torch.tensor([0.12, 0.0, -0.03], dtype=torch.float32),
    "heel": torch.tensor([-0.06, 0.0, -0.03], dtype=torch.float32),
}

with CFG.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
base_cfg = cfg["base"]
body_model = BodyModel(
    bm_fname=base_cfg["smplh_model_path"],
    dmpl_fname=base_cfg["dmpls_model_path"],
    num_betas=16,
    num_dmpls=8,
).to(DEVICE)
body_model.eval()
fk = RobotKinematics(base_cfg["urdf_path"], device=str(DEVICE))
foot_links = list(base_cfg.get("foot_names") or ["left_ankle_roll_link", "right_ankle_roll_link"])
fk.set_target_links(foot_links)
fk_dof_names = list(fk.get_joint_names())


def load_motion(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def source_feet(motion: dict) -> torch.Tensor:
    source_path = Path(motion.get("source_amass_file") or motion.get("source_path"))
    frames = int(np.asarray(motion["root_pos"]).shape[0])
    fps_target = float(motion["fps"])
    data = np.load(source_path, allow_pickle=True)
    source_fps = float(data["mocap_framerate"]) if "mocap_framerate" in data else fps_target
    poses = data["poses"].astype(np.float32)
    trans = data["trans"].astype(np.float32)
    betas = data["betas"].astype(np.float32)[:16] if "betas" in data else np.zeros(16, dtype=np.float32)
    if fps_target > 0 and fps_target < source_fps:
        stride = max(1, int(round(source_fps / fps_target)))
        poses = poses[::stride]
        trans = trans[::stride]
    poses = poses[:frames]
    trans = trans[:frames]
    poses_t = torch.from_numpy(poses).to(device=DEVICE, dtype=torch.float32)
    trans_t = torch.from_numpy(trans).to(device=DEVICE, dtype=torch.float32)
    betas_t = torch.from_numpy(betas).to(device=DEVICE, dtype=torch.float32).view(1, -1).expand(frames, -1)
    hand = poses_t[:, 66:156] if poses_t.shape[1] >= 156 else torch.zeros(frames, 90, device=DEVICE)
    with torch.no_grad():
        out = body_model(
            root_orient=poses_t[:, :3],
            pose_body=poses_t[:, 3:66],
            pose_hand=hand,
            betas=betas_t,
            trans=trans_t,
        )
    return out.Jtr[:, [10, 11], :3].detach().cpu().float()


def robot_surface(motion: dict) -> torch.Tensor:
    src_dof_names = [str(x) for x in motion["dof_names"]]
    reorder = [src_dof_names.index(name) for name in fk_dof_names]
    dof = torch.from_numpy(np.asarray(motion["dof_pos"], dtype=np.float32)[:, reorder]).to(DEVICE)
    root_pos = torch.from_numpy(np.asarray(motion["root_pos"], dtype=np.float32)).to(DEVICE)
    root_euler = torch.from_numpy(
        R.from_quat(np.asarray(motion["root_rot"], dtype=np.float32)).as_euler("xyz").astype(np.float32)
    ).to(DEVICE)
    pts = []
    with torch.no_grad():
        for offset in FOOT_OFFSETS.values():
            pos = fk(
                dof,
                root_trans_offset=root_pos,
                root_rot=root_euler,
                link_trans_offset={name: offset.to(DEVICE) for name in foot_links},
            )
            pts.append(pos.detach().cpu().float())
    return torch.stack(pts, dim=2)


def compute(label: str, pkl_path: Path) -> dict:
    motion = load_motion(pkl_path)
    report = compute_contact_surface_metric_report(
        source_feet(motion),
        robot_surface(motion),
        fps=float(motion["fps"]),
        speed_threshold=0.20,
        speed_band=0.10,
        speed_tol=0.05,
        contact_clearance=0.03,
        xy_only=True,
    )
    report["motion_pkl"] = str(pkl_path)
    (OUT / f"{label}.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


a3_dir = Path("/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/visual_render_source_contact_slide/A3_final_160")
a2_dir = Path("/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/offline_eval_a1a2_rootxyz/A2_fitgraph_final")
summary = {
    "GMR_gt": compute("GMR_gt", a2_dir / "gt.pkl"),
    "A2_fitgraph_final": compute("A2_fitgraph_final", a2_dir / "pred.pkl"),
    "A3_source_contact_slide_final": compute("A3_source_contact_slide_final", a3_dir / "pred.pkl"),
}
(OUT / "combined_source_contact_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
for label, row in summary.items():
    print(label, row["foot_slide_mean_mps"], row["contact_height_mean_abs_m"], row["ground_penetration_max_m"])
PY
```

This writes:

```text
/cpfs/user/yaoyifei/gbc_runs/contact_metric_overfit_0630/offline_eval_source_contact_slide/combined_source_contact_summary.json
```

The summary must include:

- `GMR_gt`;
- `A2_fitgraph_final`;
- `A3_source_contact_slide_final`.

- [ ] **Step 6: Commit experiment note**

Append a short result section to:

```text
GBC/docs/superpowers/specs/2026-06-30-smplh-fit-graph-contact-overfit-status.md
```

Include the A3 run dir, selected checkpoint, render path, and offline metric row.

Commit:

```bash
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC add docs/superpowers/specs/2026-06-30-smplh-fit-graph-contact-overfit-status.md
PATH=/root/.local/bin:$PATH rtk proxy git -C GBC commit -m "docs: record source contact slide overfit result"
```

---

## Self-Review

- Spec coverage: The plan covers original source SMPL-H betas, velocity-only source contact labels, interval-gated target robot slide loss, train/eval wiring, and offline/render verification.
- Placeholder scan: The plan contains no unresolved placeholder strings; the render command resolves its checkpoint with shell commands before execution.
- Type consistency: `source_betas` is `(B, 16)` in trainer code and `(16,)` per dataset sample; contact labels are `(B, T, 2)`; target robot sole centers are `(B, T, 2, 2)` before loss.
- Scope check: This plan does not change model architecture or add contact as an encoder input. It only changes physical-loss supervision and the metrics used to evaluate it.

## Follow-Up: Metric Contract Corrections

- The implementation now logs raw planted foot speed metrics in trainer/eval:
  `foot_slide_mean_mps`, `foot_slide_max_mps`, and `foot_slide_frac`. The existing `foot_slide`
  key remains the squared hinge loss used for optimization and should not be compared directly to
  offline `foot_slide_mean_mps`. `foot_slide_frac` uses `--foot-slide-metric-speed-tol`
  (default `0.05` m/s), independent of the optimization dead zone `--foot-slide-speed-tol`.
- The corrected contact source is now the default: `--physics-contact-source source_smplh`.
  `target_fit` remains as the explicit legacy fallback.
- The root-translation world transform is wired, but root rotation is still not; the next contract
  change should add `reference_root_rot` / root orientation before treating trainer world-space
  surface losses as fully equivalent to exported/offline world metrics.
