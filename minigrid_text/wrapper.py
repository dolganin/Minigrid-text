from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import gymnasium as gym
from gymnasium import spaces

from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT


_IGNORED_OBJECTS = {"unseen", "empty", "floor", "agent"}
_VISIBLE_OBJECTS = {"wall", "door", "key", "ball", "box", "goal", "lava"}


@dataclass(frozen=True)
class TextDescriptionConfig:
    include_walls: bool = True
    join_sentences: bool = True
    separator: str = " "
    include_transition_text: bool = True


def _pluralize_steps(distance: int) -> str:
    return f"{distance} step" if distance == 1 else f"{distance} steps"


def _indefinite_article(phrase: str) -> str:
    return "an" if phrase[0].lower() in "aeiou" else "a"


def _relative_position(view_x: int, view_y: int, agent_x: int, agent_y: int) -> list[tuple[int, str]]:
    offsets: list[tuple[int, str]] = []

    dx = view_x - agent_x
    dy = agent_y - view_y

    if dx < 0:
        offsets.append((abs(dx), "left"))
    elif dx > 0:
        offsets.append((dx, "right"))

    if dy > 0:
        offsets.append((dy, "forward"))

    if not offsets:
        return [(0, "here")]

    return offsets


def _format_position(parts: Iterable[tuple[int, str]]) -> str:
    rendered = []
    for distance, direction in parts:
        if direction == "here":
            rendered.append("here")
        else:
            rendered.append(f"{_pluralize_steps(distance)} {direction}")
    return " and ".join(rendered)


def describe_minigrid_observation(obs_image, carrying=None, include_walls: bool = True) -> list[str]:
    descriptions: list[str] = []

    width, height, _ = obs_image.shape
    agent_x = width // 2
    agent_y = height - 1

    if carrying is not None:
        descriptions.append(f"You carry {_indefinite_article(carrying.color)} {carrying.color} {carrying.type}.")

    if include_walls:
        for step_y in range(agent_y - 1, -1, -1):
            obj_name = IDX_TO_OBJECT[int(obs_image[agent_x, step_y, 0])]
            if obj_name in {"unseen", "empty"}:
                continue
            if obj_name == "wall":
                distance = agent_y - step_y
                descriptions.append(f"You see a wall {_pluralize_steps(distance)} forward.")
            break

        for step_x in range(agent_x - 1, -1, -1):
            obj_name = IDX_TO_OBJECT[int(obs_image[step_x, agent_y, 0])]
            if obj_name in {"unseen", "empty"}:
                continue
            if obj_name == "wall":
                distance = agent_x - step_x
                descriptions.append(f"You see a wall {_pluralize_steps(distance)} left.")
            break

        for step_x in range(agent_x + 1, width):
            obj_name = IDX_TO_OBJECT[int(obs_image[step_x, agent_y, 0])]
            if obj_name in {"unseen", "empty"}:
                continue
            if obj_name == "wall":
                distance = step_x - agent_x
                descriptions.append(f"You see a wall {_pluralize_steps(distance)} right.")
            break

    for view_x in range(width):
        for view_y in range(height):
            obj_idx, color_idx, state = [int(v) for v in obs_image[view_x, view_y]]
            obj_name = IDX_TO_OBJECT[obj_idx]

            if obj_name in _IGNORED_OBJECTS:
                continue
            if obj_name not in _VISIBLE_OBJECTS:
                continue
            if obj_name == "wall":
                continue
            if view_x == agent_x and view_y == agent_y:
                continue

            color_name = IDX_TO_COLOR[color_idx]
            position = _format_position(_relative_position(view_x, view_y, agent_x, agent_y))

            if obj_name == "door":
                state_name = {0: "open", 1: "closed", 2: "locked"}[state]
                phrase = f"{state_name} {color_name} door"
            else:
                phrase = f"{color_name} {obj_name}"

            article = _indefinite_article(phrase)
            descriptions.append(f"You see {article} {phrase} {position}.")

    return descriptions


def build_text_dump(obs: dict) -> str:
    parts = []
    if obs.get("last_action_text"):
        parts.append(obs["last_action_text"])
    if obs.get("transition_text"):
        parts.append(obs["transition_text"])
    if obs.get("text_description"):
        parts.append(f"Current observation: {obs['text_description']}")
    return " ".join(parts)


def _action_name(env, action: int) -> str:
    mapping = {
        int(env.actions.left): "turn left",
        int(env.actions.right): "turn right",
        int(env.actions.forward): "move forward",
        int(env.actions.pickup): "pick up",
        int(env.actions.drop): "drop",
        int(env.actions.toggle): "toggle",
        int(env.actions.done): "done",
    }
    return mapping.get(int(action), f"action {action}")


def describe_transition(
    env,
    action: int,
    prev_pos,
    prev_dir: int,
    prev_carrying,
    reward: float,
    terminated: bool,
    truncated: bool,
) -> tuple[str, str]:
    action_text = f"You chose to {_action_name(env, action)}."

    curr_pos = tuple(int(v) for v in env.agent_pos)
    prev_pos = tuple(int(v) for v in prev_pos)
    curr_dir = int(env.agent_dir)
    curr_carrying = getattr(env, "carrying", None)

    if int(action) == int(env.actions.left):
        transition = "You turned left."
    elif int(action) == int(env.actions.right):
        transition = "You turned right."
    elif int(action) == int(env.actions.forward):
        if curr_pos != prev_pos:
            transition = "You moved forward."
        else:
            transition = "You tried to move forward, but something blocked your way."
    elif int(action) == int(env.actions.pickup):
        if prev_carrying is None and curr_carrying is not None:
            transition = f"You picked up a {curr_carrying.color} {curr_carrying.type}."
        else:
            transition = "You tried to pick something up, but nothing changed."
    elif int(action) == int(env.actions.drop):
        if prev_carrying is not None and curr_carrying is None:
            transition = f"You dropped the {prev_carrying.color} {prev_carrying.type}."
        else:
            transition = "You tried to drop an object, but nothing changed."
    elif int(action) == int(env.actions.toggle):
        transition = "You toggled the object in front of you."
    elif int(action) == int(env.actions.done):
        transition = "You ended your turn."
    else:
        transition = "You acted."

    episode_event = ""
    if terminated:
        if reward > 0:
            episode_event = "The episode ended successfully."
        else:
            episode_event = "The episode ended in failure."
    elif truncated:
        episode_event = "The episode ended because you ran out of steps."
    elif curr_dir != prev_dir and int(action) in {int(env.actions.left), int(env.actions.right)}:
        episode_event = "You are now facing a new direction."

    return action_text, f"{transition} {episode_event}".strip()


class TextObservationWrapper(gym.Wrapper):
    """
    Add a textual observation to standard Minigrid observations.

    The wrapper keeps the original observation intact and appends:
    - `text_description`: a single string
    - `text_descriptions`: a tuple of per-sentence descriptions
    """

    def __init__(self, env: gym.Env, config: TextDescriptionConfig | None = None):
        super().__init__(env)
        self.config = config or TextDescriptionConfig()

        if not isinstance(env.observation_space, spaces.Dict):
            raise TypeError("TextObservationWrapper expects a Dict observation space")

        obs_spaces = dict(env.observation_space.spaces)
        obs_spaces["text_description"] = spaces.Text(max_length=4096)
        obs_spaces["text_descriptions"] = spaces.Tuple(tuple([spaces.Text(max_length=512)] * 128))
        obs_spaces["last_action_text"] = spaces.Text(max_length=256)
        obs_spaces["transition_text"] = spaces.Text(max_length=512)
        obs_spaces["episode_event_text"] = spaces.Text(max_length=256)
        obs_spaces["text_prompt"] = spaces.Text(max_length=8192)
        self.observation_space = spaces.Dict(obs_spaces)

    def _augment_observation(
        self,
        obs: dict,
        *,
        last_action_text: str = "",
        transition_text: str = "",
        episode_event_text: str = "",
    ) -> dict:
        obs = dict(obs)
        carrying = getattr(self.unwrapped, "carrying", None)
        descriptions = describe_minigrid_observation(
            obs_image=obs["image"],
            carrying=carrying,
            include_walls=self.config.include_walls,
        )
        if self.config.join_sentences:
            joined = self.config.separator.join(descriptions)
        else:
            joined = "\n".join(descriptions)

        obs["text_description"] = joined
        obs["text_descriptions"] = tuple(descriptions)
        obs["last_action_text"] = last_action_text
        obs["transition_text"] = transition_text
        obs["episode_event_text"] = episode_event_text

        prompt_parts = []
        if self.config.include_transition_text:
            if last_action_text:
                prompt_parts.append(last_action_text)
            if transition_text:
                prompt_parts.append(transition_text)
            if episode_event_text and episode_event_text not in transition_text:
                prompt_parts.append(episode_event_text)
        if joined:
            prompt_parts.append(f"Current observation: {joined}")
        obs["text_prompt"] = self.config.separator.join(prompt_parts)
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        obs = self._augment_observation(
            obs,
            transition_text="A new episode has started.",
        )
        info = dict(info)
        info["text_descriptions"] = list(obs["text_descriptions"])
        info["transition_text"] = obs["transition_text"]
        info["text_prompt"] = obs["text_prompt"]
        return obs, info

    def step(self, action):
        prev_pos = tuple(int(v) for v in self.unwrapped.agent_pos)
        prev_dir = int(self.unwrapped.agent_dir)
        prev_carrying = getattr(self.unwrapped, "carrying", None)
        obs, reward, terminated, truncated, info = self.env.step(action)
        last_action_text, transition_full_text = describe_transition(
            self.unwrapped,
            action,
            prev_pos,
            prev_dir,
            prev_carrying,
            reward,
            terminated,
            truncated,
        )
        episode_event_text = ""
        if terminated:
            episode_event_text = (
                "The episode ended successfully." if reward > 0 else "The episode ended in failure."
            )
        elif truncated:
            episode_event_text = "The episode ended because you ran out of steps."

        obs = self._augment_observation(
            obs,
            last_action_text=last_action_text,
            transition_text=transition_full_text,
            episode_event_text=episode_event_text,
        )
        info = dict(info)
        info["text_descriptions"] = list(obs["text_descriptions"])
        info["last_action_text"] = obs["last_action_text"]
        info["transition_text"] = obs["transition_text"]
        info["episode_event_text"] = obs["episode_event_text"]
        info["text_prompt"] = obs["text_prompt"]
        return obs, reward, terminated, truncated, info
