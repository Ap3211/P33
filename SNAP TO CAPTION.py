import requests
from PIL import Image
from io import BytesIO
from colorama import Fore, Style
from config import HF_API_KEY


IMAGE_PATH = "test.jpg"
VIT_GPT2_ENDPOINT = "https://api-inference.huggingface.co/models/nlpconnect/vit-gpt2-image-captioning"
GPT2_ENDPOINT = "https://api-inference.huggingface.co/models/gpt2"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

def load_image(path):
    try:
        with open(path, "rb") as img_file:
            return img_file.read()
    except Exception as e:
        print(Fore.RED + f"Error loading image: {e}" + Style.RESET_ALL)
        return None

def generate_caption(image_bytes):
    response = requests.post(VIT_GPT2_ENDPOINT, headers=HEADERS, files={"file": image_bytes})
    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        print(Fore.RED + f"Caption generation failed: {response.text}" + Style.RESET_ALL)
        return None

def expand_caption(caption):
    prompt = f"Describe this in about 30 words: {caption}"
    payload = {"inputs": prompt}
    response = requests.post(GPT2_ENDPOINT, headers=HEADERS, json=payload)
    if response.status_code == 200:
        return response.json()[0]["generated_text"]
    else:
        print(Fore.RED + f"Expansion failed: {response.text}" + Style.RESET_ALL)
        return None

def main():
    print(Fore.CYAN + "Opening image..." + Style.RESET_ALL)
    image_bytes = load_image(IMAGE_PATH)
    if not image_bytes:
        return

    print(Fore.CYAN + "Generating caption..." + Style.RESET_ALL)
    caption = generate_caption(image_bytes)
    if not caption:
        return

    print(Fore.GREEN + f"Caption: {caption}" + Style.RESET_ALL)
    choice = input(Fore.YELLOW + "Would you like a longer version? (yes/no): " + Style.RESET_ALL).strip().lower()

    if choice == "yes":
        print(Fore.CYAN + "Expanding caption..." + Style.RESET_ALL)
        expanded = expand_caption(caption)
        if expanded:
            print(Fore.GREEN + f"Expanded Description: {expanded}" + Style.RESET_ALL)

if __name__ == "__main__":
    main()
