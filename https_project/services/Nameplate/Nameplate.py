import os
# import sys
# import json
# import time
import logging
import gc
import re
import cv2
import numpy as np
from PIL import Image
# import onnxruntime as ort
from services.BaseTask.BaseTask import BaseTask

# 引入框架公共组件
from common.OCRProcessor import nameplate_ocr_manager
from common.YoloProcessor import yolo_manager

# 引入框架日志
logger = logging.getLogger("gpro7")

# ================= 全局配置与单例模型加载 =================

# # 模型路径配置
# # 优先级：环境变量 > 项目根目录/models/best.onnx
# PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "yolomodel", "best.onnx")
# YOLO_MODEL_PATH = os.environ.get("NAMEPLATE_MODEL_PATH", DEFAULT_MODEL_PATH)


# class YoloSessionManager:
#     """
#     单例模式管理 ONNX 会话，避免每次请求都重新加载模型
#     """
#     _instance = None
#     _session = None
#
#     def __new__(cls):
#         if cls._instance is None:
#             cls._instance = super(YoloSessionManager, cls).__new__(cls)
#         return cls._instance
#
#     def get_session(self):
#         if self._session is None:
#             if not os.path.exists(YOLO_MODEL_PATH):
#                 logger.error(f"电线杆铭牌 YOLO 模型文件不存在：{YOLO_MODEL_PATH}")
#                 raise FileNotFoundError(f"YOLO model not found at {YOLO_MODEL_PATH}")
#
#             providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
#             try:
#                 self._session = ort.InferenceSession(YOLO_MODEL_PATH, providers=providers)
#                 provider_name = self._session.get_providers()[0]
#                 logger.info(f"[Nameplate] YOLO 模型加载成功，运行设备：{provider_name}")
#             except Exception as e:
#                 logger.error(f"[Nameplate] YOLO 模型加载失败：{e}")
#                 raise e
#         return self._session


# # 初始化全局 YOLO 管理器
# yolo_manager = YoloSessionManager()

# ================= 核心配置数据 =================

KEYWORDS_INCLUDE = ["变", "专", "线", "号", "kV", "kv", "KV", "Kv", "支", "站", "刀闸", "开关", "令克", "熔断", "路",
                    "门口", "旁", "台区", "村", "工程局", "有限公司"]
KEYWORDS_EXCLUDE = ["热线", "抢修热线", "微信", "服务", "务线", "电网", "专科"]
CORRECTION_MAP = {
    "基建交支": "基建变支", "基建交克": "基建变支", "基建资支": "基建变支",
    "基建委支": "基建变支", "基建支支": "基建变支", "中建七周": "中建七局",
    "专变发": "专变支", "专变克": "专变支", "专变友": "专变支"
}
WRONG_PREFIXES = ['OkV', 'OKV', 'Okv', '0kV', '0KV', '0kv', 'okV', 'oKV', 'okv', 'TOkV', 'TOKV', 'TOkv', 'IOkV', 'IOKV',
                  'IOkv']
CORRECT_PREFIX = '10kV'


# ================= 工具函数 =================

class Nameplate(BaseTask):
    def ensure_bgr(self, img):
        if img is None:
            return None
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        channels = img.shape[2]
        if channels == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif channels == 3:
            return img
        else:
            return img[:, :, :3]


    def cv_imread(self, filePath):
        """读取中文路径图片，处理 EXIF 旋转"""
        try:
            with open(filePath, 'rb') as f:
                file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            cv_img = cv2.imdecode(file_bytes, -1)
        except Exception as e:
            logger.warning(f"读取文件失败：{filePath}, error: {e}")
            return None

        if cv_img is None:
            return None

        try:
            pil_img = Image.open(filePath)
            exif = pil_img._getexif()
            if exif:
                orientation = exif.get(274, 1)
                if orientation == 3:
                    cv_img = cv2.rotate(cv_img, cv2.ROTATE_180)
                elif orientation == 6:
                    cv_img = cv2.rotate(cv_img, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 8:
                    cv_img = cv2.rotate(cv_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        except Exception:
            pass
        return cv_img


    def sorted_boxes(self, dt_boxes, texts, scores):
        if len(dt_boxes) == 0:
            return [], [], []
        items = list(zip(dt_boxes, texts, scores))
        items.sort(key=lambda x: (x[0][0][1], x[0][0][0]))

        final_items = []
        if len(items) == 0:
            return [], [], []

        current_row = [items[0]]
        for i in range(1, len(items)):
            prev_y = current_row[-1][0][0][1]
            curr_y = items[i][0][0][1]
            if abs(curr_y - prev_y) < 100:
                current_row.append(items[i])
            else:
                current_row.sort(key=lambda x: x[0][0][0])
                final_items.extend(current_row)
                current_row = [items[i]]

        if current_row:
            current_row.sort(key=lambda x: x[0][0][0])
            final_items.extend(current_row)

        sorted_boxes_res = [item[0] for item in final_items]
        sorted_texts_res = [item[1] for item in final_items]
        sorted_scores_res = [item[2] for item in final_items]

        return np.array(sorted_boxes_res), sorted_texts_res, sorted_scores_res


    def clean_text(self, text):
        if len(text) <= 1:
            return None
        has_hash_num = bool(re.search(r'#\d+', text))
        if not has_hash_num:
            if not any(k in text for k in KEYWORDS_INCLUDE):
                return None
            if any(k in text for k in KEYWORDS_EXCLUDE):
                return None
        for error_word, correct_word in CORRECTION_MAP.items():
            if error_word in text:
                text = text.replace(error_word, correct_word)
        return text


    def fix_voltage_prefix(self, texts):
        fixed_texts = []
        for text in texts:
            fixed = text
            for wrong in WRONG_PREFIXES:
                if text.startswith(wrong) and not text.endswith('站'):
                    fixed = CORRECT_PREFIX + text[len(wrong):]
                    break
            fixed_texts.append(fixed)
        return fixed_texts


    def letterbox_image(self, img, target_size=640):
        h, w = img.shape[:2]
        scale = min(target_size / w, target_size / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_img = cv2.resize(img, (new_w, new_h))
        img_padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        x_start = (target_size - new_w) // 2
        y_start = (target_size - new_h) // 2
        img_padded[y_start:y_start + new_h, x_start:x_start + new_w] = resized_img
        pad = (x_start, y_start, target_size - new_w - x_start, target_size - new_h - y_start)
        return img_padded, scale, pad


    def detect_objects(self, session, img):
        if img is None:
            return None, []

        img = self.ensure_bgr(img)
        if img is None:
            return None, []

        h, w = img.shape[:2]
        img_padded, scale, pad = self.letterbox_image(img, target_size=640)

        img_blob = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_blob = np.transpose(img_blob, (2, 0, 1))[None, :, :, :]

        try:
            outputs = session.run(None, {session.get_inputs()[0].name: img_blob})[0][0]
        except Exception as e:
            logger.error(f"[Nameplate] YOLO 推理失败：{e}")
            return img, []

        boxes_xywh = []
        scores = []

        for i in range(outputs.shape[1]):
            score = np.max(outputs[4:, i])
            if score > 0.25:
                cx, cy, bw, bh = outputs[:4, i]
                x1 = int((cx - pad[0] - bw / 2) / scale)
                y1 = int((cy - pad[1] - bh / 2) / scale)
                x2 = int((cx - pad[0] + bw / 2) / scale)
                y2 = int((cy - pad[1] + bh / 2) / scale)

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 > x1 and y2 > y1:
                    boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                    scores.append(score)

        if not boxes_xywh:
            return img, []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, 0.25, 0.45)
        final_boxes = []

        if len(indices) > 0:
            for i in indices:
                idx = i[0] if isinstance(i, (list, np.ndarray)) else i
                x, y, bw, bh = boxes_xywh[idx]
                final_boxes.append([x, y, x + bw, y + bh])

        return img, final_boxes


    def recognize_and_process(self, img_crop):
        """
        执行 OCR 并返回清洗后的文本列表
        """
        img_crop = self.ensure_bgr(img_crop)
        if img_crop is None:
            return []

        try:
            # 直接使用 nameplate_ocr_manager 内部的 PaddleOCR 实例进行预测
            results = nameplate_ocr_manager.ocr.predict(input=img_crop)

            if not results:
                return []

            res_data = results[0] if isinstance(results, list) and len(results) > 0 else results

            polys = []
            texts = []
            scores = []

            # 兼容多种返回结构
            if isinstance(res_data, dict):
                polys = res_data.get('rec_polys', []) or res_data.get('dt_polys', [])
                texts = res_data.get('rec_texts', [])
                scores = res_data.get('rec_scores', [])

            # 如果上面没解析出来，尝试扁平化列表结构
            if not texts and isinstance(results, list):
                all_texts = []
                all_polys = []
                all_scores = []
                for page_res in results:
                    if isinstance(page_res, list):
                        for line_res in page_res:
                            if isinstance(line_res, dict):
                                all_texts.extend(line_res.get('rec_texts', []))
                                all_polys.extend(line_res.get('dt_polys', []) or line_res.get('rec_polys', []))
                                all_scores.extend(line_res.get('rec_scores', []))
                if all_texts:
                    polys = all_polys
                    texts = all_texts
                    scores = all_scores

            if not polys:
                if texts:
                    cleaned = [self.clean_text(t) for t in texts]
                    return [t for t in cleaned if t]
                return []

            dt_boxes_array = np.array(polys)
            _, sorted_texts, _ = self.sorted_boxes(dt_boxes_array, texts, scores)

            cleaned_texts = []
            for t in sorted_texts:
                cleaned = self.clean_text(t)
                if cleaned:
                    cleaned_texts.append(cleaned)

            cleaned_texts = self.fix_voltage_prefix(cleaned_texts)

            return cleaned_texts

        except Exception as e:
            logger.error(f"[Nameplate] OCR 处理异常：{e}", exc_info=True)
            return []


    # ================= 主逻辑入口 =================

    def process(self, image_path: str) -> dict:
        """
        框架调用入口：电线杆铭牌识别
        :param image_path: 图片绝对路径
        :return: dict {success: bool, result: dict, error_message: str}
        """
        logger.debug(f"[Nameplate] 开始处理：{image_path}")

        try:
            # 1. 获取 YOLO 会话 (单例)
            session = yolo_manager.get_session()

            # 2. 读取图片
            original_img = self.cv_imread(image_path)
            if original_img is None:
                return {
                    "success": False,
                    "result": {},
                    "error_message": "无法读取图片"
                }

            # 3. YOLO 检测
            _, boxes = self.detect_objects(session, original_img)

            if not boxes:
                return {
                    "success": True,
                    "result": {"Image_Name": os.path.basename(image_path), "result": {}},
                    "error_message": "未检测到铭牌目标"
                }

            # 4. OCR 识别
            current_img_texts = []
            filename = os.path.basename(image_path)

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                crop_img = original_img[y1:y2, x1:x2]

                if crop_img.size == 0:
                    continue

                texts = self.recognize_and_process(crop_img)
                if texts:
                    current_img_texts.append(texts)

            # 5. 构建结果
            result_dict = {}
            for i, plate_list in enumerate(current_img_texts, start=1):
                result_dict[f"Nameplate_{i}"] = plate_list

            final_result = {
                "Image_Name": filename,
                "result": result_dict
            }

            logger.debug(f"[Nameplate] 识别完成，找到 {len(current_img_texts)} 个铭牌区域")

            return {
                "success": True,
                "result": final_result,
                "error_message": None
            }

        except FileNotFoundError as fe:
            logger.error(f"[Nameplate] 文件错误：{fe}")
            return {
                "success": False,
                "result": {},
                "error_message": str(fe)
            }
        except Exception as e:
            logger.error(f"[Nameplate] 处理过程中发生未知错误：{e}", exc_info=True)
            return {
                "success": False,
                "result": {},
                "error_message": str(e)
            }
        finally:
            gc.collect()