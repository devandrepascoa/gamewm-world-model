"""Check VAE dashboard artifacts against the legacy EDM media convention."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from gamewm.train.residual96_eval import check_media
from gamewm.train.residual96_runtime import recover
from gamewm.train.vae96_media import write_dashboard_media


def test_dashboard_media_uses_legacy_cohorts_and_full_file_set(tmp_path):
    try:
        check_media()
    except RuntimeError as exc:
        pytest.skip(str(exc))

    dataset = tmp_path / "data"
    levels = []
    for split in ("test", "train"):
        for folder in ("shards", "actions", "mixed"):
            (dataset / folder / split).mkdir(parents=True)
        for i in range(7):
            name = f"{split}_{i}"
            length = 52 if i == 0 else 60
            frames = np.broadcast_to(np.arange(length, dtype=np.uint8)[:, None, None, None] + i * 10,
                                     (length, 64, 96, 3))
            np.save(dataset / "shards" / split / name, frames)
            np.save(dataset / "actions" / split / name, (np.arange(length, dtype=np.uint8) + i) % 12)
            np.save(dataset / "mixed" / split / name, np.arange(length) == 1)
            levels.append({"name": name, "split": split})
    (dataset / "manifest.json").write_text(json.dumps({"levels": levels}))
    preview_ids = [6, 0, 4, 2, 3, 5]
    (dataset / "cohorts.json").write_text(json.dumps({"preview": [f"test_{i}" for i in preview_ids]}))
    selected = [6, 4, 2, 3, 5]
    calls = []

    def stub_rollout(frames, actions):
        calls.append(frames.shape)
        assert frames[:, 0, 0, 0, 0].tolist() == [10 * i + 1 for i in selected]
        assert actions[:, 0].tolist() == selected
        assert actions[:, 4].tolist() == [i + 4 for i in selected]
        return frames[:, 4:]

    write_dashboard_media(tmp_path, 2000, dataset, stub_rollout)
    assert calls == [(5, 52, 3, 64, 96)]
    samples = tmp_path / "samples"
    expected = {"media_manifest.json", "step_0002000_s0.mp4", "step_0002000_s0.png"}
    for ctx in range(5):
        tag = f"0002000_ctx{ctx}"
        expected.update({f"compare_step{tag}_3s.mp4", f"gt_{tag}_3s.mp4", f"long_{tag}_3s.mp4",
                         f"short_{tag}_12f.mp4", f"short_model_{tag}_12f.mp4", f"step{tag}_3s_grid.png",
                         f"train_gt_{tag}_3s.mp4"})
    assert {p.name for p in samples.iterdir()} == expected
    manifest = json.loads((samples / "media_manifest.json").read_text())
    assert manifest["context_counts"] == {"preview": 5, "train": 5}
    assert [clip["name"] for clip in manifest["contexts"]] == [f"test_{i}" for i in selected]
    assert [clip["name"] for clip in manifest["train_contexts"]] == [f"train_{i}" for i in range(1, 6)]
    assert all(clip["s0"] == 1 and clip["mixed_slots"] == 1 for clip in manifest["contexts"])
    assert (samples / "step_0002000_s0.mp4").read_bytes() == (samples / "compare_step0002000_ctx0_3s.mp4").read_bytes()
    assert (samples / "step_0002000_s0.png").read_bytes() == (samples / "step0002000_ctx0_3s_grid.png").read_bytes()

    if shutil.which("ffprobe"):
        for file, n in (("long_0002000_ctx4_3s.mp4", 48), ("short_model_0002000_ctx4_12f.mp4", 12)):
            result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                              "-show_entries", "stream=codec_name,r_frame_rate,nb_frames",
                                              "-of", "json", str(samples / file)])
            stream = json.loads(result)["streams"][0]
            assert (stream["codec_name"], stream["r_frame_rate"], int(stream["nb_frames"])) == ("h264", "16/1", n)
    recover(tmp_path, 1999)
    assert not list(samples.iterdir())

    (dataset / "cohorts.json").write_text(json.dumps({"preview": ["test_4"]}))
    write_dashboard_media(tmp_path, 2500, dataset, lambda frames, actions: frames[:, 4:])
    manifest = json.loads((samples / "media_manifest.json").read_text())
    assert manifest["context_counts"] == {"preview": 1, "train": 5}
    assert (samples / "compare_step0002500_ctx0_3s.mp4").is_file()
    assert not (samples / "compare_step0002500_ctx1_3s.mp4").exists()
    assert (samples / "train_gt_0002500_ctx4_3s.mp4").is_file()
