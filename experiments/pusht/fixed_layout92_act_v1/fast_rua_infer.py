"""Run the pinned Fast-RUA checkpoint on one saved decision (local files only)."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("decision", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    content = []
    images = []
    for camera in CAMERAS:
        content.extend([{"type": "text", "text": camera}, {"type": "image"}])
        with Image.open(args.decision / (camera + ".png")) as image:
            images.append(image.convert("RGB"))
    content.append({"type": "text", "text": (args.decision / "prompt.txt").read_text()})
    chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    (args.decision / "rendered_chat.txt").write_text(chat)
    inputs = processor(text=[chat], images=images, return_tensors="pt").to("cuda")
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.weights, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    infer_start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=64, use_cache=True)
    answer = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(json.dumps(dict(answer=answer, tokens=int(inputs.input_ids.shape[1]),
                          inference_seconds=time.monotonic()-infer_start,
                          elapsed_seconds=time.monotonic()-started,
                          peak_mib=torch.cuda.max_memory_allocated()/2**20)))


if __name__ == "__main__":
    main()
