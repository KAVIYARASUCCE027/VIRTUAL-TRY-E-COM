
import os
import sys
import logging
import random
import time
import requests
import cv2
import numpy as np
from PIL import Image
import gradio as gr

# Configure logging for HuggingFace Spaces debugging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("OutfitAnyone")

# HeyBeauty API credentials (set via env vars: ApiUrl, OpenId, ApiKey, OssUrl)
ApiUrl = os.environ.get('ApiUrl', '')
OpenId = os.environ.get('OpenId', '')
ApiKey = os.environ.get('ApiKey', '')
OssUrl = os.environ.get('OssUrl', '')

# HuggingFace Spaces env detection for debug logs
HF_SPACE = os.environ.get("SPACE_ID") or os.environ.get("SYSTEM") == "spaces"
if HF_SPACE:
    logger.info("Running on HuggingFace Spaces")

proj_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(proj_dir, 'Datas')
tmpFolder = "tmp"
os.makedirs(tmpFolder, exist_ok=True)

# Max dimensions for safe resize (avoid OOM on Spaces)
MAX_IMAGE_DIM = 1024

# Supported image extensions for robust upload handling
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP')


def safe_load_image(img_input):
    """
    Robust image loader: accepts filepath (str), PIL Image, or numpy array.
    Validates input, converts to RGB numpy array, resizes safely.
    Returns (np.ndarray in RGB, None on failure).
    """
    if img_input is None:
        logger.warning("safe_load_image: input is None")
        return None
    try:
        if isinstance(img_input, str):
            if not os.path.isfile(img_input):
                logger.warning(f"safe_load_image: file not found: {img_input}")
                return None
            img = Image.open(img_input)
        elif isinstance(img_input, Image.Image):
            img = img_input
        elif isinstance(img_input, np.ndarray):
            if img_input.size == 0:
                logger.warning("safe_load_image: empty numpy array")
                return None
            # Assume RGB if 3 channels, else convert from BGR
            if len(img_input.shape) == 2:
                img = Image.fromarray(img_input)
            elif img_input.shape[2] == 3:
                img = Image.fromarray(img_input[:, :, ::-1])  # BGR -> RGB
            else:
                img = Image.fromarray(img_input[:, :, :3][:, :, ::-1])
        else:
            logger.warning(f"safe_load_image: unsupported type {type(img_input)}")
            return None

        img = img.convert("RGB")
        arr = np.array(img)

        # Safe resize to avoid memory spikes on Spaces
        h, w = arr.shape[:2]
        if max(h, w) > MAX_IMAGE_DIM:
            scale = MAX_IMAGE_DIM / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            arr = np.array(img)

        return arr
    except Exception as e:
        logger.exception(f"safe_load_image failed: {e}")
        return None


def image_to_cv2_bgr(rgb_arr):
    """Convert RGB numpy array to BGR for OpenCV/cv2.imwrite."""
    if rgb_arr is None:
        return None
    return rgb_arr[:, :, ::-1].copy()


def get_cloth_examples():
    cloth_dir = os.path.join(data_dir, 'ClothImgs')
    examples = []
    if not os.path.isdir(cloth_dir):
        logger.warning(f"ClothImgs dir not found: {cloth_dir}")
        return examples
    for f in sorted(os.listdir(cloth_dir)):
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            cloth_id = os.path.splitext(f)[0]
            cloth_path = os.path.join(cloth_dir, f)
            if os.path.isfile(cloth_path):
                examples.append([cloth_id, cloth_path])
    examples = examples[::-1]
    return examples


def get_pose_examples():
    pose_dir = os.path.join(data_dir, 'PoseImgs')
    examples = []
    if not os.path.isdir(pose_dir):
        logger.warning(f"PoseImgs dir not found: {pose_dir}")
        return examples
    for f in sorted(os.listdir(pose_dir)):
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            pose_id = os.path.splitext(f)[0]
            pose_path = os.path.join(pose_dir, f)
            if os.path.isfile(pose_path):
                examples.append([pose_id, pose_path])
    return examples

def get_result_example(cloth_id, pose_id):
    result_dir = os.path.join(data_dir, 'ResultImgs')
    res_path = os.path.join(result_dir, f"{cloth_id}_{pose_id}.jpg")
    return res_path


def getAllInfs(apiUrl, openId, apiKey, clientIp):
    params = {'openId': openId, 'apiKey': apiKey, 'ipId': clientIp}
    ret = requests.get(f"{apiUrl}/api/all_infs", params=params)
    res = []
    if ret.status_code == 200 and 'data' in ret.json():
        records = ret.json()['data']['records']
        for record in records:
            res.append({
                'pose': OssUrl + record['body_url'] + "?thumbnail/768x768>",
                'res': OssUrl + record['showUrl'] + "?thumbnail/768x768>"
            })
    return res


def upload_pose_img(apiUrl, openId, apiKey, clientIp, timeId, img):
    img_arr = safe_load_image(img)
    if img_arr is None:
        return 0
    fileName = clientIp.replace(".", "") + str(timeId) + ".jpg"
    local_path = os.path.join(tmpFolder, fileName)
    bgr = image_to_cv2_bgr(img_arr)
    if not cv2.imwrite(local_path, bgr):
        logger.error(f"Failed to write pose image: {local_path}")
        return 0
    params = {'openId': openId, 'apiKey': apiKey, 'ipId': clientIp,
              'timeId': str(timeId), 'fileName': fileName}
    ret = requests.get(f"{apiUrl}/api/inf_upload", params=params)
    res = 0
    if ret.status_code == 200 and 'data' in ret.json():
        upload_url = ret.json()['data']
        if 'running' in upload_url:
            res = -1
        elif 'no_coin' in upload_url:
            res = -2
        else:
            with open(local_path, 'rb') as file:
                response = requests.put(upload_url, data=file)
                if response.status_code == 200:
                    res = 1
    if os.path.exists(local_path):
        os.remove(local_path)
    return res


def publicClothSwap(apiUrl, openId, apiKey, clientIp, clothId, timeId, size):
    params = {'openId': openId, 'apiKey': apiKey, 'ipId': clientIp,
              'timeId': timeId, 'clothId': clothId, 'bmi': size}
    ret = requests.get(f"{apiUrl}/api/cloth_swap", params=params)
    if ret.status_code == 200 and 'data' in ret.json():
        return ret.json()['data']
    return 0


def getInfRes(apiUrl, openId, apiKey, clientIp, timeId):
    params = {'openId': openId, 'apiKey': apiKey, 'ipId': clientIp, 'timeId': timeId}
    ret = requests.get(f"{apiUrl}/api/getInfRes", params=params)
    if ret.status_code == 200 and 'data' in ret.json():
        return ret.json()['data']
    return 0

