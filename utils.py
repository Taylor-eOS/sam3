import readline
import os
import sys
from PIL import Image
from settings import MODEL_NAME

IMAGE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

def list_images(image_dir):
    if not os.path.isdir(image_dir):
        return []
    return sorted(f for f in os.listdir(image_dir) if f.lower().endswith(IMAGE_EXTENSIONS))

def choose_image():
    names = list_images(IMAGE_DIR)
    if not names:
        return input(f"No images found in {IMAGE_DIR}. Path to input image: ").strip()
    print(f"Images in {IMAGE_DIR}:")
    for number, name in enumerate(names, start=1):
        print(f"  {number}. {name}")
    while True:
        answer = input(f"Pick an image (1): ").strip() or "1"
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return os.path.join(IMAGE_DIR, names[int(answer) - 1])
        print("Invalid choice.")

def parse_args():
    image_path = choose_image()
    if not image_path:
        print("No image path given.")
        sys.exit(1)
    text_prompt = input('Object to segment (e.g. The woman): ').strip() or "The woman"
    if not text_prompt:
        print("No text prompt given.")
        sys.exit(1)
    return image_path, text_prompt

def load_model():
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN environment variable is not set.")
        sys.exit(1)
    import torch
    from transformers import Sam3Model, Sam3Processor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Sam3Model.from_pretrained(MODEL_NAME, device_map=device, token=token)
    processor = Sam3Processor.from_pretrained(MODEL_NAME, token=token)
    return model, processor, device

def load_image(image_path):
    if not os.path.isfile(image_path):
        print(f"Could not find image {image_path}")
        sys.exit(1)
    return Image.open(image_path).convert("RGB")
