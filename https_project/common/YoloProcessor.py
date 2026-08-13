import os
import logging
import onnxruntime as ort
import cv2
import numpy as np
import threading
from ultralytics import YOLO

logger = logging.getLogger("gpro7")
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
#MODEL_SUB_PATH = os.path.join("models", "Yolo", "YoloForNameplate.onnx")
#DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, MODEL_SUB_PATH)
# 优先级：环境变量 > 动态计算路径
#YOLO_MODEL_PATH = os.environ.get("NAMEPLATE_MODEL_PATH", DEFAULT_MODEL_PATH)

'''
class YoloProcessor:
    _instance = None
    _session = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(YoloProcessor, cls).__new__(cls)
        return cls._instance

    def get_session(self):
        if self._session is None:
            if not os.path.exists(YOLO_MODEL_PATH):
                # 增加调试日志，方便排查路径问题
                logger.error(f"电线杆铭牌 YOLO 模型文件不存在：{YOLO_MODEL_PATH}")
                logger.error(f"当前脚本目录: {CURRENT_DIR}")
                logger.error(f"推导根目录: {PROJECT_ROOT}")
                raise FileNotFoundError(f"YOLO model not found at {YOLO_MODEL_PATH}")

            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            try:
                self._session = ort.InferenceSession(YOLO_MODEL_PATH, providers=providers)
                provider_name = self._session.get_providers()[0]
                logger.info(f"[Nameplate] YOLO 模型加载成功，运行设备：{provider_name}")
            except Exception as e:
                logger.error(f"[Nameplate] YOLO 模型加载失败：{e}")
                raise e
        return self._session
'''

class YoloProcessor:
    def __init__(self, type="default"):
        self.type = type
        self._lock = threading.Lock()
        
        if self.type == "default":
            self._model_path = os.path.join(PROJECT_ROOT, "models", "Yolo", "YoloForNameplate.onnx")
            self._session = None
        elif self.type == "gx_pn":
            self._model_path = os.path.join(PROJECT_ROOT, "models", "Yolo", "GuangXi_PoleNameplate.pt")
            self._model = None
            self._init_and_warmup_pt()  
        else:
            raise ValueError(f"Unsupported YoloProcessor type: {type}")

    def _init_and_warmup_pt(self):
        if not os.path.exists(self._model_path):
            logger.error(f"[Nameplate] gx_pn PT模型文件不存在: {self._model_path}")
            raise FileNotFoundError(f"Model not found: {self._model_path}")
            
        with self._lock:
            try:
                logger.info("[Nameplate] 正在加载 gx_pn (.pt) 模型...")
                self._model = YOLO(self._model_path)
                
                logger.info("[Nameplate] 开始预热 gx_pn 模型...")
                #640x640的假图片
                dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
                self._model.predict(source=dummy_img, verbose=False)
                
                logger.info("[Nameplate] gx_pn 模型预热完毕...")
            except Exception as e:
                logger.error(f"[Nameplate] gx_pn 模型加载/预热失败: {e}")
                raise e

    def get_session(self):
        if self._session is None:
            if not os.path.exists(self._model_path):
                logger.error(f"电线杆铭牌 YOLO 模型文件不存在：{self._model_path}")
                logger.error(f"当前脚本目录: {CURRENT_DIR}")
                logger.error(f"推导根目录: {PROJECT_ROOT}")
                raise FileNotFoundError(f"YOLO model not found at {self._model_path}")

            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            try:
                self._session = ort.InferenceSession(self._model_path, providers=providers)
                provider_name = self._session.get_providers()[0]
                logger.info(f"[Nameplate] YOLO 模型加载成功，运行设备：{provider_name}")
            except Exception as e:
                logger.error(f"[Nameplate] YOLO 模型加载失败：{e}")
                raise e
        return self._session

    def _predict_pt(self, image_path):
        if self._model is None:
             raise RuntimeError("PyTorch model was not properly initialized.")
        results = self._model.predict(
            source=image_path,
            conf=0.6,
            iou=0.4,
            save=False,
            save_crop=False,
            verbose=False 
        )

        result = results[0]
        img = result.orig_img
        output_dir = os.path.dirname(image_path)
        os.makedirs(output_dir, exist_ok=True)
        valid_count = 0

        for idx, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            #conf = float(box.conf[0])
            crop_img = img[y1:y2, x1:x2]
            
            if crop_img.size > 0:
                base_name = os.path.basename(image_path).split('.')[0]
                save_path = os.path.join(output_dir, f"{base_name}_yolo_{valid_count}.jpg")
                cv2.imwrite(save_path, crop_img)
                valid_count += 1
                
        return valid_count

yolo_manager = YoloProcessor("default")
gx_pn_yolo_manager = YoloProcessor("gx_pn")