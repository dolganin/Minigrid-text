from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.dump_text_episode import dump_episode


class DumpEpisodeTests(unittest.TestCase):
    def test_dump_episode_writes_log_and_frames(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "dump"
            log_path = dump_episode(
                env_id="MiniGrid-MemoryS13-v0",
                output_dir=out_dir,
                seed=0,
                actions=None,
                num_random_steps=3,
                gif_fps=0.5,
            )

            self.assertTrue(log_path.exists())
            self.assertTrue((out_dir / "step_00_world.png").exists())
            self.assertTrue((out_dir / "step_00_pov.png").exists())
            self.assertTrue((out_dir / "step_01_world.png").exists())
            self.assertTrue((out_dir / "step_01_pov.png").exists())
            self.assertTrue((out_dir / "episode_world.gif").exists())
            self.assertTrue((out_dir / "episode_pov.gif").exists())

            text = log_path.read_text(encoding="utf-8")
            self.assertIn("STEP 0", text)
            self.assertIn("Prompt:", text)
            self.assertIn("Current observation:", text)
            self.assertIn("Action:", text)
            self.assertIn("Transition:", text)


if __name__ == "__main__":
    unittest.main()
