"""Download demo data from HuggingFace Space."""
import os
import requests

BASE = "https://huggingface.co/spaces/selfit-camera/OutfitAnyone-in-the-Wild/resolve/main"
PROJ = os.path.dirname(os.path.abspath(__file__))

# Minimal set for demo: 1 cloth, 1 pose, 1 result
FILES = [
    "Datas/ClothImgs/209.jpg",
    "Datas/PoseImgs/pose_0.jpg",
    "Datas/ResultImgs/209_pose_0.jpg",
]

def main():
    for rel in FILES:
        url = f"{BASE}/{rel}"
        out = os.path.join(PROJ, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            print(f"Skip (exists): {rel}")
            continue
        print(f"Downloading {rel}...")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(out, "wb") as f:
            f.write(r.content)
    print("Done.")

if __name__ == "__main__":
    main()
