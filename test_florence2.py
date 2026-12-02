#!/usr/bin/env python3
"""Florence-2 動作確認スクリプト.

使い方:
    source /root/florence2_ws/venv/bin/activate
    python /root/florence2_ws/test_florence2.py [画像パス] [--model florence-community/Florence-2-large]
"""
import argparse
import time

import requests
import torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

SAMPLE_URL = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="画像パス (省略時はサンプル画像をダウンロード)")
    ap.add_argument("--model", default="florence-community/Florence-2-base")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = Florence2ForConditionalGeneration.from_pretrained(args.model, dtype=dtype).to(device)
    processor = AutoProcessor.from_pretrained(args.model)

    if args.image:
        image = Image.open(args.image).convert("RGB")
    else:
        image = Image.open(requests.get(SAMPLE_URL, stream=True).raw).convert("RGB")

    for task in ["<CAPTION>", "<DETAILED_CAPTION>", "<OD>"]:
        inputs = processor(text=task, images=image, return_tensors="pt").to(device, dtype)
        t0 = time.time()
        ids = model.generate(**inputs, max_new_tokens=1024, num_beams=3, do_sample=False)
        text = processor.batch_decode(ids, skip_special_tokens=False)[0]
        result = processor.post_process_generation(text, task=task, image_size=image.size)
        print(f"{task} ({time.time() - t0:.2f}s): {result}")


if __name__ == "__main__":
    main()
