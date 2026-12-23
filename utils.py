import warnings
import os
import json
import numpy as np
import cv2
from tqdm import tqdm
import mediapipe as mp
from PIL import Image
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
import requests
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

warnings.filterwarnings("ignore")

# https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
HAND_LANDMARKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "hand_landmarker.task")


class MediapipeEngine:
    def __init__(self, model_asset_path=HAND_LANDMARKER_PATH):
        # mediapipe 1.x removed mp.solutions; the Tasks API works on 0.10 and 1.x.
        # Pass the bytes, not the path: mediapipe can't open model paths on Windows.
        with open(model_asset_path, "rb") as f:
            base_options = python.BaseOptions(model_asset_buffer=f.read())
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=10,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        ))

    def __call__(self, image):
        image = np.array(image)
        # image = self.resize_image(image)

        annotations = self.detect(image.copy())
        mask = self.prepare_mask(image, annotations)
        return Image.fromarray(image), Image.fromarray(mask)

    def detect(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image)

        # 进行手部检测
        rgb = np.ascontiguousarray(image[..., :3])  # drop alpha, SRGB takes 3 channels
        results = self.hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        annotations = []
        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                # 获取所有关键点的坐标
                coords = np.array([(lm.x, lm.y, lm.z) for lm in hand_landmarks])
    
                # 计算边界框
                x_min, y_min, _ = np.min(coords, axis=0)
                x_max, y_max, _ = np.max(coords, axis=0)
    
                # 转换为图像坐标
                H, W, _ = image.shape
                x_min, y_min = int(x_min * W), int(y_min * H)
                x_max, y_max = int(x_max * W), int(y_max * H)

                # loosen bbox
                dynamic_resize = 0.15
                padding = 30

                bb_xpad = max(int((x_max - x_min + 1) * dynamic_resize), padding)
                bb_ypad = max(int((y_max - y_min + 1) * dynamic_resize), padding)
                bbx_min = max(int(x_min - bb_xpad), 0)
                bbx_max = min(int(x_max + bb_xpad), W-1)
                bby_min = max(int(y_min - bb_ypad), 0)
                bby_max = min(int(y_max + bb_ypad), H-1)

                annotations.append({
                    'bbox': [bbx_min, bby_min, bbx_max, bby_max],
                    'landmarks': coords
                })
        return annotations
    
    def prepare_mask(self, image, annotations):
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for annotation in annotations:
            bbox = annotation['bbox']
            cv2.rectangle(mask, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 255, -1)
        return mask

    def resize_image(self, image, target_size=1024):
        h, w = image.shape[:2]
    
        # 计算长边
        long_side = max(h, w)
    
        # 计算缩放比例
        scale = target_size / long_side
    
        # 计算新的尺寸
        new_h = int(h * scale)
        new_w = int(w * scale)
    
        # 使用cv2.resize进行缩放
        resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
        return resized_image


class ImageCaptioner:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16).to("cuda")

    def load_image(self, image_path):
        if image_path.startswith('http'):
            return Image.open(requests.get(image_path, stream=True).raw).convert('RGB')
        else:
            return Image.open(image_path).convert('RGB')

    def generate_caption(self, image, conditional_text="a photography of"):
        if conditional_text:
            inputs = self.processor(image, conditional_text, return_tensors="pt").to("cuda", torch.float16)
        else:
            inputs = self.processor(image, return_tensors="pt").to("cuda", torch.float16)

        out = self.model.generate(**inputs)
        return self.processor.decode(out[0], skip_special_tokens=True)
