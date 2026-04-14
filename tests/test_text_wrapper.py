from __future__ import annotations

import unittest

import gymnasium as gym
import minigrid

from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT

from minigrid_text import TextObservationWrapper
from minigrid_text.wrapper import describe_minigrid_observation


def _visible_non_wall_objects(image):
    found = []
    width, height, _ = image.shape
    agent_x = width // 2
    agent_y = height - 1

    for x in range(width):
        for y in range(height):
            if (x, y) == (agent_x, agent_y):
                continue
            obj, color, state = [int(v) for v in image[x, y]]
            obj_name = IDX_TO_OBJECT[obj]
            if obj_name in {"unseen", "empty", "floor", "agent", "wall"}:
                continue
            found.append((obj_name, IDX_TO_COLOR[color], state))
    return found


class TextWrapperTests(unittest.TestCase):
    def test_wrapper_adds_text_fields(self):
        env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
        obs, info = env.reset(seed=0)

        self.assertIn("text_description", obs)
        self.assertIn("text_descriptions", obs)
        self.assertIn("transition_text", obs)
        self.assertIn("text_prompt", obs)
        self.assertTrue(obs["text_description"])
        self.assertEqual(list(obs["text_descriptions"]), info["text_descriptions"])
        self.assertEqual(obs["transition_text"], "A new episode has started.")

    def test_descriptions_cover_visible_objects(self):
        env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
        obs, _ = env.reset(seed=0)

        sentences = " ".join(obs["text_descriptions"])
        for obj_name, color_name, state in _visible_non_wall_objects(obs["image"]):
            if obj_name == "door":
                door_state = {0: "open", 1: "closed", 2: "locked"}[state]
                expected = f"{door_state} {color_name} door"
            else:
                expected = f"{color_name} {obj_name}"
            self.assertIn(expected, sentences)

    def test_text_changes_after_movement(self):
        env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
        obs0, _ = env.reset(seed=0)
        obs1, _, _, _, _ = env.step(env.unwrapped.actions.forward)

        self.assertNotEqual(obs0["text_description"], obs1["text_description"])
        self.assertEqual(obs1["last_action_text"], "You chose to move forward.")
        self.assertIn("You moved forward.", obs1["transition_text"])

    def test_split_view_mentions_terminal_objects(self):
        env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
        obs, _ = env.reset(seed=0)
        env.step(env.unwrapped.actions.forward)
        obs, _, _, _, _ = env.step(env.unwrapped.actions.forward)

        text = " ".join(obs["text_descriptions"])
        self.assertIn("green key", text)
        self.assertIn("green ball", text)

    def test_helper_is_deterministic(self):
        env = gym.make("MiniGrid-MemoryS13-v0")
        obs, _ = env.reset(seed=3)
        carrying = env.unwrapped.carrying

        first = describe_minigrid_observation(obs["image"], carrying=carrying)
        second = describe_minigrid_observation(obs["image"], carrying=carrying)
        self.assertEqual(first, second)

    def test_turn_transition_is_explicit(self):
        env = TextObservationWrapper(gym.make("MiniGrid-MemoryS13-v0"))
        env.reset(seed=0)
        obs, _, _, _, info = env.step(env.unwrapped.actions.left)

        self.assertEqual(obs["last_action_text"], "You chose to turn left.")
        self.assertIn("You turned left.", obs["transition_text"])
        self.assertEqual(info["transition_text"], obs["transition_text"])


if __name__ == "__main__":
    unittest.main()
