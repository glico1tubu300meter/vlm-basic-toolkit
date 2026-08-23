"""
Image captioning with Qwen2.5-VL-7B-Instruct (4bit, local, GTX 1080 Ti).

Same setup pattern as the other scripts in this project: 4bit NF4
quantization via bitsandbytes, disable_mmap=True to avoid the Windows
mmap+H:\HeavyData segfault seen with the text-only Qwen2.5-7B model.

Usage:
    conda activate lora
    python caption_image.py <image_path> [--prompt "質問文"]

Examples:
    python caption_image.py sample.png
    python caption_image.py sample.png --prompt "この画像に写っているキャラクターの服装を説明して"
"""

import argparse
import sys

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_PROMPT = "この画像に何が写っているか、日本語で詳しく説明してください。"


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


def caption(processor, model, image_path, prompt, max_new_tokens=300):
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
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    generated = output_ids[:, inputs.input_ids.shape[1]:]
    result = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return result[0].strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max_new_tokens", type=int, default=300)
    args = parser.parse_args()

    print(f"Loading {MODEL_NAME} ...")
    processor, model = load_model()

    print(f"Captioning: {args.image_path}")
    result = caption(processor, model, args.image_path, args.prompt, args.max_new_tokens)

    print("\n=== Caption ===")
    print(result)


if __name__ == "__main__":
    main()
