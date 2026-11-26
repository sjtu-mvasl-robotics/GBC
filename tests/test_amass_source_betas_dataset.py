from pathlib import Path

import numpy as np

from GBC_MUJICA.data_preparation.gbc_retargeting.amass_sequence10_dataset import (
    AMASSFileInfo,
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
        files=(AMASSFileInfo(path=str(motion_path), num_frames=8, source_num_frames=8, source_fps=20.0),),
        window=4,
        stride=4,
        target_fps=20.0,
        cache_size=2,
    )

    sample = dataset[0]
    assert "source_betas" in sample
    assert tuple(sample["source_betas"].shape) == (16,)
    np.testing.assert_allclose(sample["source_betas"].numpy(), betas)
