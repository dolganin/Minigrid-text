# Minigrid-text

Minimal text wrapper for `minigrid` environments, starting with `MemoryEnv`.

The wrapper keeps the original observation and appends:

- `text_description`: one joined textual observation
- `text_descriptions`: individual sentences

The sentence format follows the BabyAI-Text / GLAM setup from Carta et al.:

- `You see a <object> <location>.`
- `You see an open/closed/locked <color> door <location>.`
- `You carry a <color> <object>.`

Locations are expressed in the egocentric frame used by Minigrid:

- `N step(s) forward`
- `N step(s) left`
- `N step(s) right`
- combinations such as `2 steps left and 3 steps forward`

## Example

```python
import gymnasium as gym
import minigrid

from minigrid_text import TextObservationWrapper

env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
obs, info = env.reset(seed=0)

print(obs["text_description"])
```

## Validation

Run:

```bash
source /opt/minigrid_env/bin/activate
python -m unittest discover -s tests -v
```

What is validated:

- the wrapper adds text fields without removing the original image observation
- visible objects in the encoded Minigrid observation appear in the text
- the text changes after movement
- at the `MemoryEnv` split, both terminal objects are mentioned
- the text generator is deterministic

## Dump One Episode

To generate a step-by-step log plus images for manual inspection:

```bash
source /opt/minigrid_env/bin/activate
python scripts/dump_text_episode.py --env-id MiniGrid-MemoryS13-v0 --seed 0
```

Artifacts are written to `artifacts/text_episode_dump/`:

- `episode_log.txt`: textual trace seen by the agent
- `step_XX_world.ppm`: full rendered world
- `step_XX_pov.ppm`: agent point-of-view render
