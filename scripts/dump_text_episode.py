from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import gymnasium as gym
import minigrid
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minigrid_text import TextObservationWrapper, build_text_dump


ACTION_NAMES = {
    "left": 0,
    "right": 1,
    "forward": 2,
    "pickup": 3,
    "drop": 4,
    "toggle": 5,
    "done": 6,
}
ACTION_IDS_TO_NAMES = {value: key for key, value in ACTION_NAMES.items()}


def save_png(path: Path, frame: np.ndarray) -> None:
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 frame, got {frame.shape}")
    Image.fromarray(frame).save(path)


def save_gif(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        return
    duration_ms = max(100, int(1000 / max(fps, 0.01)))
    pil_frames = [Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)) for frame in frames]
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def sample_random_actions(env, rng: random.Random, num_steps: int) -> list[str]:
    action_ids = [
        int(env.unwrapped.actions.left),
        int(env.unwrapped.actions.right),
        int(env.unwrapped.actions.forward),
        int(env.unwrapped.actions.pickup),
        int(env.unwrapped.actions.drop),
        int(env.unwrapped.actions.toggle),
    ]
    return [ACTION_IDS_TO_NAMES[rng.choice(action_ids)] for _ in range(num_steps)]


def dump_episode(
    env_id: str,
    output_dir: Path,
    seed: int,
    actions: list[str] | None = None,
    num_random_steps: int = 12,
    gif_fps: float = 1.0,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    env = TextObservationWrapper(gym.make(env_id, render_mode="rgb_array"))
    rng = random.Random(seed)

    obs, _ = env.reset(seed=seed)
    if actions is None:
        actions = sample_random_actions(env, rng, num_random_steps)
    log_lines = []
    world_frames: list[np.ndarray] = []
    pov_frames: list[np.ndarray] = []

    def write_step(step_idx: int, action_name: str | None) -> None:
        world_frame = env.render()
        pov_frame = env.unwrapped.get_pov_render(tile_size=32)
        world_frames.append(world_frame.copy())
        pov_frames.append(pov_frame.copy())
        save_png(output_dir / f"step_{step_idx:02d}_world.png", world_frame)
        save_png(output_dir / f"step_{step_idx:02d}_pov.png", pov_frame)

        log_lines.append(f"STEP {step_idx}")
        if action_name is None:
            log_lines.append("Action: <reset>")
        else:
            log_lines.append(f"Action: {action_name}")
        log_lines.append(f"Prompt: {obs['text_prompt']}")
        log_lines.append(f"Transition: {build_text_dump(obs)}")
        log_lines.append("Sentences:")
        for sentence in obs["text_descriptions"]:
            log_lines.append(f"- {sentence}")
        log_lines.append("")

    write_step(0, None)

    for step_idx, action_name in enumerate(actions, start=1):
        action = ACTION_NAMES[action_name]
        obs, reward, terminated, truncated, _ = env.step(action)
        write_step(step_idx, action_name)
        log_lines.append(
            f"Reward: {reward:.4f} | terminated={terminated} | truncated={truncated}"
        )
        log_lines.append("")
        if terminated or truncated:
            break

    log_path = output_dir / "episode_log.txt"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    save_gif(output_dir / "episode_world.gif", world_frames, fps=gif_fps)
    save_gif(output_dir / "episode_pov.gif", pov_frames, fps=gif_fps)
    env.close()
    return log_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="MiniGrid-MemoryS13-v0")
    parser.add_argument("--output-dir", default="artifacts/text_episode_dump")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=["random", "manual"], default="random")
    parser.add_argument("--num-random-steps", type=int, default=12)
    parser.add_argument("--gif-fps", type=float, default=1.0)
    parser.add_argument(
        "--actions",
        nargs="*",
        default=None,
        choices=sorted(ACTION_NAMES.keys()),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    actions = args.actions if args.policy == "manual" else None
    log_path = dump_episode(
        env_id=args.env_id,
        output_dir=output_dir,
        seed=args.seed,
        actions=actions,
        num_random_steps=args.num_random_steps,
        gif_fps=args.gif_fps,
    )
    print(log_path)


if __name__ == "__main__":
    main()
