"""Inputs of the benchmarks, shared by all inference engines."""

import numpy as np
from PIL import Image

VLA0_TOKENS_PER_ACTION = 35  # VLA-0 writes an action as 7 integers with up to 4 digits and separates them by spaces
VLA0_INSTRUCTION = "pick up the object"
LIBERO_INSTRUCTIONS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate. "
    "put both the alphabet soup and the tomato sauce in the basket. "
    "open the top drawer and put the bowl inside. "
    "turn on the stove and put the moka pot on it. "
    "put the white mug on the left plate and put the yellow and white mug on the right plate. "
    "pick up the book and place it in the back compartment of the caddy. "
    "put the black bowl in the bottom drawer of the cabinet and close it. "
    "pick up the alphabet soup and place it in the basket. "
    "pick up the cream cheese and place it in the basket. "
    "put the wine bottle on top of the cabinet. "
    "push the plate to the front of the stove. "
    "put the cream cheese in the bowl. "
    "put the bowl on the stove. "
)


def random_image():
    return Image.fromarray(np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8))


def vla0_instruction(tokenizer, num_tokens):
    """An instruction of num_tokens tokens: the default one, or the beginning of the LIBERO instructions."""
    for text in (VLA0_INSTRUCTION, LIBERO_INSTRUCTIONS):
        text = tokenizer.decode(tokenizer(text).input_ids[:num_tokens]).strip()
        if len(tokenizer(text).input_ids) == num_tokens:
            return text
    raise ValueError(f"no instruction of {num_tokens} tokens")


def vla0_system_prompt(num_actions):
    return (
        f"Analyze the input image and predict robot actions for the next {num_actions} timesteps. "
        f"Each action has 7 dimensions. Output a single sequence of {7 * num_actions} integers (0-1000 each), "
        f"representing the {num_actions} timesteps sequentially. "
        "Provide only space separated numbers. Nothing else."
    )


def vla0_prompt(num_actions, instruction, image="<|vision_start|><|image_pad|><|vision_end|>"):
    return (
        f"<|im_start|>system\n{vla0_system_prompt(num_actions)}<|im_end|>\n"
        f"<|im_start|>user\n{image}{instruction}<|im_end|>\n<|im_start|>assistant\n"
    )
