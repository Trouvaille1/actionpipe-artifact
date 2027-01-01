"""Success rate on LIBERO.

python benchmarks/libero_eval.py --model openvla --suite libero_spatial --system actionpipe
"""

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from transformers import AutoProcessor, LogitsProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

from actionpipe import minivla, openvla, vla0
from inputs import vla0_prompt
from workloads import load_openvla

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
WAIT_STEPS = 10  # the objects fall at the beginning of an episode
NO_ACTION = [0, 0, 0, 0, 0, 0, -1]


def binarize_gripper(action):
    """Maps the gripper action from [0, 1] with 1 = open to -1 = open and 1 = close."""
    action[-1] = -np.sign(2 * action[-1] - 1)
    return action


class OpenVLAPolicy:
    resolution = 256

    def __init__(self, suite, pipelined):
        checkpoint = f"openvla/openvla-7b-finetuned-{suite.replace('_', '-')}"
        self.model = load_openvla(checkpoint)
        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        self.unnorm_key = suite if suite in self.model.norm_stats else f"{suite}_no_noops"
        self.options = {"do_sample": False}
        if pipelined:
            openvla.enable_actionpipe(self.model)
            self.options = {"flush": True}

    def __call__(self, obs, instruction):
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, self.preprocess(obs)).to("cuda", dtype=torch.bfloat16)
        return binarize_gripper(self.model.predict_action(**inputs, unnorm_key=self.unnorm_key, **self.options))

    @staticmethod
    def preprocess(obs):
        """Same as OpenVLA: resizes the image like the training data and crops 90% of its area."""
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")  # TensorFlow would reserve the GPU memory
        image = tf.io.decode_image(tf.image.encode_jpeg(obs["agentview_image"][::-1, ::-1]), expand_animations=False)
        image = tf.image.resize(image, (224, 224), method="lanczos3", antialias=True)
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8)
        image = tf.image.convert_image_dtype(image, tf.float32)
        margin = (1 - tf.sqrt(0.9)) / 2
        box = [margin, margin, margin + tf.sqrt(0.9), margin + tf.sqrt(0.9)]
        image = tf.image.crop_and_resize(image[None], [box], [0], (224, 224))[0]
        image = tf.image.convert_image_dtype(tf.clip_by_value(image, 0, 1), tf.uint8, saturate=True)
        return Image.fromarray(image.numpy())


class NumbersOnly(LogitsProcessor):
    """Restricts the text to digits, spaces and the end-of-sequence token."""

    def __init__(self, tokenizer):
        self.allowed = [tokenizer(x).input_ids[0] for x in "0123456789 "] + [tokenizer.eos_token_id]

    def __call__(self, input_ids, scores):
        restricted = torch.full_like(scores, -torch.inf)
        restricted[:, self.allowed] = scores[:, self.allowed]
        return restricted


class VLA0Policy:
    resolution = 256

    def __init__(self, suite, pipelined):
        files = ["model_last/*", "dataset_stats.pkl"]
        checkpoint = Path(snapshot_download("ankgoyal/vla0-libero", allow_patterns=files))
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            checkpoint / "model_last", torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        self.processor = AutoProcessor.from_pretrained(checkpoint / "model_last")
        self.numbers_only = NumbersOnly(self.processor.tokenizer)
        stats = pickle.loads((checkpoint / "dataset_stats.pkl").read_bytes())["out_ori_act"]
        self.low, self.high = stats["min"], stats["max"]
        self.options = {"do_sample": False, "max_new_tokens": 35}
        if pipelined:
            vla0.enable_actionpipe(self.model)
            self.options = {"flush": True}

    def __call__(self, obs, instruction):
        # VLA-0 is trained to predict 8 actions. Only the first one is decoded.
        prompt, image = vla0_prompt(8, instruction), self.preprocess(obs)
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to("cuda")
        outputs = self.model.generate(**inputs, logits_processor=[self.numbers_only], **self.options)
        text = self.processor.decode(outputs[0, inputs["input_ids"].shape[1] :])
        numbers = re.findall(r"\d+", text.split(self.processor.tokenizer.eos_token)[0])[:7]
        if len(numbers) < 7:
            numbers = [500] * 7  # the middle of the range, as in VLA-0
        action = self.low + np.array(numbers, dtype=np.float32) / 1000 * (self.high - self.low)
        action[-1] = 1 if action[-1] > 0 else -1
        return action

    @staticmethod
    def preprocess(obs):
        """Crops both camera images to 224 x 224 and places them side by side."""
        cameras = [obs["agentview_image"], obs["robot0_eye_in_hand_image"]]
        image = np.concatenate([camera[::-1, ::-1][16:240, 16:240] for camera in cameras], axis=1)
        # VLA-0 converts the image to floats and back, which decreases some values by 1.
        return Image.fromarray(((image / 255).astype(np.float32) * 255).astype(np.uint8))


class MiniVLAPolicy:
    resolution = 224

    def __init__(self, suite, pipelined):
        self.model = minivla.MiniVLA(suite, attn_implementation="sdpa")
        self.options = {}
        if pipelined:
            minivla.enable_actionpipe(self.model)
            self.options = {"flush": True}

    def __call__(self, obs, instruction):
        inputs = self.model.prepare_inputs(Image.fromarray(obs["agentview_image"][::-1]), instruction)
        return binarize_gripper(self.model.predict_action(**inputs, **self.options))


POLICIES = {"openvla": OpenVLAPolicy, "vla0": VLA0Policy, "minivla": MiniVLAPolicy}


def run_episode(env, initial_state, policy, instruction, max_steps):
    env.reset()
    env.set_init_state(initial_state)
    for _ in range(WAIT_STEPS):
        obs, _, _, _ = env.step(NO_ACTION)
    for _ in range(max_steps):
        obs, _, done, _ = env.step(policy(obs, instruction))
        if done:
            return True
    return False


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=POLICIES, default="openvla")
    parser.add_argument("--suite", choices=MAX_STEPS, default="libero_spatial")
    parser.add_argument("--system", choices=["hf", "actionpipe"], default="actionpipe")
    parser.add_argument("--tasks", type=int, nargs="+", help="task numbers, all tasks by default")
    parser.add_argument("--episodes", type=int, default=50, help="episodes per task")
    args = parser.parse_args()

    set_seed(7)
    policy = POLICIES[args.model](args.suite, args.system == "actionpipe")
    suite = benchmark.get_benchmark_dict()[args.suite]()
    results = []
    for i in args.tasks or range(suite.n_tasks):
        task = suite.get_task(i)
        env = OffScreenRenderEnv(
            bddl_file_name=str(Path(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)),
            camera_heights=policy.resolution,
            camera_widths=policy.resolution,
        )
        env.seed(0)
        for state in suite.get_task_init_states(i)[: args.episodes]:
            results.append(run_episode(env, state, policy, task.language, MAX_STEPS[args.suite]))
            print(f"task {i}: {results[-1]}, {sum(results)} of {len(results)} episodes successful", flush=True)
        env.close()
    print(f"{args.model} {args.system} {args.suite}: success rate {100 * np.mean(results):.1f}%")


if __name__ == "__main__":
    main()
