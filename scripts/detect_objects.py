"""
Object detection with Qwen2.5-VL: ask the model for bounding boxes of
objects in an image (in JSON form), then draw them onto the image for
visual verification.

Qwen2.5-VL returns bbox coordinates in the image's actual pixel space
(not normalized 0-1000), so no coordinate rescaling is needed.

Usage:
    conda activate lora
    python detect_objects.py <image_path> --out ../data/detected.png

    # ask for specific objects instead of "everything notable"
    python detect_objects.py <image_path> --objects "人物,空,建物" --out ../data/detected.png
"""

import argparse
import json
import re
import sys

import torch
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

COLORS = ["red", "yellow", "blue", "lime", "cyan", "magenta", "orange", "white"]


def build_prompt(objects):
    target = f"次の要素({objects})" if objects else "画像内の主要な要素"
    return (
        f"{target}それぞれの位置を検出し、bbox_2dとlabelを含むJSON配列で出力してください。"
        "他の説明文は不要で、JSON配列だけを出力してください。"
        '例: [{"bbox_2d": [x1, y1, x2, y2], "label": "person"}]'
    )


def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.float16,
        disable_mmap=True,
    )
    model.eval()
    return processor, model


def detect(processor, model, image_path, prompt, max_new_tokens=400):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    generated = output_ids[:, inputs.input_ids.shape[1]:]
    raw = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return raw


def parse_detections(raw_text):
    match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find a JSON array in model output:\n{raw_text}")
    return json.loads(match.group(0))


def draw_detections(image_path, detections, out_path):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for i, det in enumerate(detections):
        color = COLORS[i % len(COLORS)]
        bbox = det["bbox_2d"]
        label = det.get("label", "")
        draw.rectangle(bbox, outline=color, width=4)
        draw.text((bbox[0] + 4, bbox[1] + 4), label, fill=color)
    img.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--objects", default=None, help="Comma-separated object names to detect (default: let the model pick).")
    parser.add_argument("--out", default="detected.png", help="Where to save the annotated image.")
    parser.add_argument("--max_new_tokens", type=int, default=400)
    args = parser.parse_args()

    print(f"Loading {MODEL_NAME} ...")
    processor, model = load_model()

    prompt = build_prompt(args.objects)
    print(f"Detecting objects in: {args.image_path}")
    raw = detect(processor, model, args.image_path, prompt, args.max_new_tokens)
    print(f"\n=== Raw model output ===\n{raw}\n")

    detections = parse_detections(raw)
    print(f"Parsed {len(detections)} detection(s):")
    for det in detections:
        print(f"  {det['label']}: {det['bbox_2d']}")

    draw_detections(args.image_path, detections, args.out)
    print(f"\nSaved annotated image to: {args.out}")


if __name__ == "__main__":
    main()
