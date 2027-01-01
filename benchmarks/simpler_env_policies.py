"""Policies for SimplerEnv. third_party/patches/SimplerEnv-OpenVLA.patch adds them to its entry point."""

import functools

import numpy as np
import tensorflow as tf
from PIL import Image
from simpler_env.policies.openvla.openvla_model import OpenVLAInference
from transforms3d.euler import euler2axangle

from actionpipe import minivla, openvla


class OpenVLAActionPipe(OpenVLAInference):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        openvla.enable_actionpipe(self.vla)
        self.vla.predict_action = functools.partial(self.vla.predict_action, flush=True)


class MiniVLA(OpenVLAInference):
    """MiniVLA-VQ on the WidowX robot, with the image and action processing of openvla-mini."""

    def __init__(self, pipelined, action_scale=1.0):
        self.model = minivla.MiniVLA("bridge_dataset", attn_implementation="sdpa")
        self.options = {}
        if pipelined:
            minivla.enable_actionpipe(self.model)
            self.options = {"flush": True}
        self.action_scale = action_scale
        self.image_size = [224, 224]

    def reset(self, task_description):
        self.task_description = task_description

    def step(self, image, task_description=None, *args, **kwargs):
        inputs = self.model.prepare_inputs(self.preprocess(image), task_description or self.task_description)
        action = self.model.predict_action(**inputs, **self.options)
        raw_action = {"world_vector": action[:3], "rotation_delta": action[3:6], "open_gripper": action[6:]}
        axis, angle = euler2axangle(*action[3:6])
        return raw_action, {
            "world_vector": action[:3] * self.action_scale,
            "rot_axangle": axis * angle * self.action_scale,
            "gripper": np.sign(2 * action[6:] - 1),
            "terminate_episode": np.array([0.0]),
        }

    @staticmethod
    def preprocess(image):
        """Resizes the image to the 128 x 128 pixels of the training data first."""
        image = tf.io.decode_image(tf.image.encode_jpeg(image), expand_animations=False)
        for size in (128, 224):
            image = tf.image.resize(image, (size, size), method="lanczos3", antialias=True)
        return Image.fromarray(tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy())


def make_policy(name, checkpoint, policy_setup, action_scale):
    if name == "openvla-actionpipe":
        return OpenVLAActionPipe(checkpoint, policy_setup=policy_setup, action_scale=action_scale)
    return MiniVLA(pipelined=name == "minivla-actionpipe", action_scale=action_scale)
