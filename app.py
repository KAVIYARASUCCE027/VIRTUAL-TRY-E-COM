"""
Outfit Anyone in the Wild - Production-ready Gradio App
Uses HeyBeauty API for custom uploads; pre-computed results for examples.
"""

import os
import traceback
import time
import random

from utils import (
    get_cloth_examples,
    get_pose_examples,
    get_result_example,
    safe_load_image,
    upload_pose_img,
    publicClothSwap,
    getInfRes,
    ApiUrl,
    OpenId,
    ApiKey,
    OssUrl,
)
from utils import logger

import gradio as gr


def _safe_extract_label(val):
    """Extract label from Gradio Label component (dict/str/None)."""
    if val is None:
        return ""
    if isinstance(val, dict):
        return str(val.get("label", "") or "")
    return str(val or "")


def onUpload():
    """Clear pose example selection when user uploads custom pose image."""
    return ""


def onClick(cloth_id, pose_image, pose_id, size, request: gr.Request):
    """
    Main Run handler.
    1. Example images -> pre-computed result
    2. Custom uploads -> HeyBeauty API
    """
    try:
        pose_arr = safe_load_image(pose_image)
        if pose_arr is None:
            logger.warning("onClick: no valid pose image")
            return None, "No pose image found. Please select an example or upload a photo (JPG/PNG/WEBP)."

        pose_id_val = _safe_extract_label(pose_id)
        cloth_id_val = _safe_extract_label(cloth_id)

        logger.info(f"onClick: cloth_id={cloth_id_val}, pose_id={pose_id_val}, size={size}")

        # Path 1: Pre-computed result when using examples
        if pose_id_val and cloth_id_val:
            res_path = get_result_example(cloth_id_val, pose_id_val)
            if os.path.isfile(res_path):
                logger.info(f"Pre-computed result: {res_path}")
                return res_path, "Done! Using pre-computed result. (Cloth size has no effect for examples.)"
            logger.warning(f"Pre-computed not found: {res_path}")

        # Path 2: Custom upload - HeyBeauty API
        if not all([ApiUrl, OpenId, ApiKey]):
            msg = (
                "Custom upload requires HeyBeauty API credentials. "
                "Please use the example images, or try the [HuggingFace demo](https://huggingface.co/spaces/selfit-camera/OutfitAnyone-in-the-Wild) "
                "or [ModelScope demo](https://www.modelscope.cn/studios/selfitcamera/OutfitAnyoneInTheWild/summary) for custom photos."
            )
            return None, msg

        try:
            client_ip = "127.0.0.1"
            if request is not None:
                client_obj = getattr(request, "client", None)
                if client_obj is not None:
                    client_ip = getattr(client_obj, "host", client_ip) or client_ip
                headers = getattr(request, "headers", None)
                if headers is not None and hasattr(headers, "get"):
                    xff = headers.get("x-forwarded-for")
                    if xff:
                        client_ip = str(xff).split(",")[0].strip()

            timeId = int(str(time.time()).replace(".", "")) + random.randint(1000, 9999)
            is_upload = upload_pose_img(ApiUrl, OpenId, ApiKey, client_ip, timeId, pose_image)
            if is_upload == 0:
                return None, "Failed to upload image."
            if is_upload == -1:
                return None, "A task is already running. Please wait and check the history tab."
            if is_upload == -2:
                return None, "Free trial quota exhausted."

            taskId = publicClothSwap(ApiUrl, OpenId, ApiKey, client_ip, cloth_id_val, timeId, size)
            if taskId == 0:
                return None, "Failed to create task."

            for _ in range(1):
                time.sleep(30)
                state = getInfRes(ApiUrl, OpenId, ApiKey, client_ip, timeId)
                if state == "stateIs-1":
                    return None, "Task failed (no human detected or invalid content)."
                if state == "stateIs0":
                    return None, "Task not published successfully."
                if isinstance(state, str) and len(state) > 20:
                    return state, "Task finished."
            return None, "Task created. Refresh in 5–15 minutes and check the history tab."
        except Exception as api_err:
            logger.exception(f"API flow error: {api_err}")
            return None, f"API error: {str(api_err)}"

    except Exception as e:
        logger.exception(f"onClick error: {e}\n{traceback.format_exc()}")
        return None, f"Error: {str(e)}. Please try an example image or refresh the page."


def onLoad(request: gr.Request):
    """Load history on page load."""
    try:
        if hasattr(request, "client") and request.client:
            logger.info(f"onLoad: client={request.client.host}")
    except Exception as e:
        logger.warning(f"onLoad: {e}")
    return [None] * 10


# --- Examples and defaults ---
cloth_examples = get_cloth_examples()
pose_examples = get_pose_examples()
if not cloth_examples or not pose_examples:
    logger.warning("No cloth/pose examples. Ensure Datas/ClothImgs and Datas/PoseImgs exist.")

default_cloth_id = cloth_examples[0][0] if cloth_examples else ""
default_pose_id = pose_examples[0][0] if pose_examples else ""
init_res_path = None
if default_cloth_id and default_pose_id:
    p = get_result_example(default_cloth_id, default_pose_id)
    if os.path.isfile(p):
        init_res_path = p


# --- UI (unchanged layout) ---
title = r"""
<h1 align="center">Outfit Anyone in the Wild: Get rid of Annoying Restrictions for Virtual Try-on Task</h1>
"""

description = r"""
1. After submitting the task, feel free to leave this page. Everytime you refresh this page, completed tasks will be displayed on the history tab (bind with your ip address).
2. Share your try-on photo with your friends and enjoy! 😊
"""

css = """
.gradio-container {width: 85% !important}
"""

with gr.Blocks() as demo:
    gr.Markdown(title)
    gr.Markdown(description)

    with gr.Row():
        with gr.Column():
            with gr.Column():
                cloth_image = gr.Image(
                    sources=["upload", "clipboard"],
                    type="pil",
                    label="",
                    value=None,
                )
                cloth_id = gr.Label(value=default_cloth_id, label="Clothing 3D Model", visible=False)
                example = gr.Examples(
                    inputs=[cloth_id, cloth_image],
                    examples_per_page=3,
                    examples=cloth_examples,
                )
        with gr.Column():
            with gr.Column():
                pose_image = gr.Image(
                    sources=["upload", "clipboard"],
                    type="pil",
                    label="",
                    value=None,
                )
                pose_id = gr.Label(value=default_pose_id, label="Pose Image", visible=False)
                example_pose = gr.Examples(
                    inputs=[pose_id, pose_image],
                    examples_per_page=3,
                    examples=pose_examples,
                )
                size_slider = gr.Slider(-2.5, 2.5, value=1, interactive=True, label="clothes size")

        with gr.Column():
            with gr.Column():
                run_button = gr.Button(value="Run")
                res_image = gr.Image(label="result image", value=init_res_path, type="filepath")
                info_text = gr.Textbox(value="", interactive=False, label="runtime information")

    with gr.Tab("history"):
        with gr.Row():
            his_pose_image1 = gr.HTML()
            his_res_image1 = gr.HTML()
        with gr.Row():
            his_pose_image2 = gr.HTML()
            his_res_image2 = gr.HTML()
        with gr.Row():
            his_pose_image3 = gr.HTML()
            his_res_image3 = gr.HTML()
        with gr.Row():
            his_pose_image4 = gr.HTML()
            his_res_image4 = gr.HTML()
        with gr.Row():
            his_pose_image5 = gr.HTML()
            his_res_image5 = gr.HTML()

    run_button.click(
        fn=onClick,
        inputs=[cloth_id, pose_image, pose_id, size_slider],
        outputs=[res_image, info_text],
    )
    pose_image.upload(fn=onUpload, inputs=[], outputs=[pose_id])
    demo.load(
        onLoad,
        inputs=[],
        outputs=[
            his_pose_image1, his_res_image1,
            his_pose_image2, his_res_image2,
            his_pose_image3, his_res_image3,
            his_pose_image4, his_res_image4,
            his_pose_image5, his_res_image5,
        ],
    )

if __name__ == "__main__":
    demo.queue(max_size=30)
    demo.launch(server_name="127.0.0.1", css=css)

