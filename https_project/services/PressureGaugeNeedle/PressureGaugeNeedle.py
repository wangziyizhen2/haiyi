import os
import sys
import json
import time
import logging
import subprocess
import gc
import math
import cv2
import numpy as np
from pathlib import Path
from scipy import optimize
from collections import Counter
from PIL import Image, ExifTags
import warnings
from services.BaseTask.BaseTask import BaseTask
from common.OCRProcessor import ocr_manager

# 忽略警告
warnings.filterwarnings("ignore")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 路径定义
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")

logger = logging.getLogger("gpro7")

# ===========================
# 工具函数定义
# ===========================

class PressureGaugeNeedle(BaseTask):
    def process_single_ocr(self, image_input):
        """
        兼容版：支持传入文件路径 (str) 或 内存图像数组 (numpy.ndarray)
        返回 PaddleOCR 的标准结果格式
        """
        if self.ocr is None:
            raise RuntimeError("PaddleOCR not initialized.")

        if isinstance(image_input, str):
            img_for_ocr = image_input
        elif isinstance(image_input, np.ndarray):
            img_for_ocr = image_input
        else:
            raise TypeError("Input must be file path string or numpy array")

        result = self.ocr.ocr(img=img_for_ocr)
        return result

    def find_num_zuobiao(self, words_infor):
        # """提取特定数字及其坐标"""
        num_all = []  # 数字
        word_zuobiao_all = []  # 数字的坐标
        for num in words_infor[0]['rec_texts']:
            if num in ['0.0', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '-0.1']:
                word_index = words_infor[0]['rec_texts'].index(num)  # 找到数字的位置
                word_zuobiao = words_infor[0]['dt_polys'][word_index]  # 找到数字的坐标
                # word_index_all.append(word_index)
                num_all.append(num)
                word_zuobiao_all.append(word_zuobiao)
            else:
                continue

        return num_all, word_zuobiao_all


    def fit_circle(self, points):
        """最小二乘法拟合圆"""
        points = np.array(points)
        x = points[:, 0]
        y = points[:, 1]

        def calc_R(xc, yc):
            return np.sqrt((x - xc) ** 2 + (y - yc) ** 2)

        def f_2(c):
            Ri = calc_R(*c)
            return Ri - Ri.mean()

        if len(points) == 3:
            x1, y1 = points[0]
            x2, y2 = points[1]
            x3, y3 = points[2]

            if x2 - x1 != 0:
                ma = (y2 - y1) / (x2 - x1)
            else:
                ma = 1e10

            if x3 - x2 != 0:
                mb = (y3 - y2) / (x3 - x2)
            else:
                mb = 1e10

            if abs(ma - mb) > 1e-5:
                center_x = (ma * mb * (y1 - y3) + mb * (x1 + x2) - ma * (x2 + x3)) / (2 * (mb - ma))
                if ma != 0:
                    center_y = (-1 / ma) * (center_x - (x1 + x2) / 2) + (y1 + y2) / 2
                else:
                    center_y = (-1 / mb) * (center_x - (x2 + x3) / 2) + (y2 + y3) / 2
            else:
                center_x = np.mean(x)
                center_y = np.mean(y)
            center_estimate = (center_x, center_y)
        else:
            center_estimate = (np.mean(x), np.mean(y))

        center, ier = optimize.leastsq(f_2, center_estimate)
        Ri = calc_R(*center)
        radius = Ri.mean()

        return float(center[0]), float(center[1]), float(radius)


    def get_image_orientation(self, img):
        try:
            exif = img._getexif()
            if exif:
                for tag, value in exif.items():
                    decoded = ExifTags.TAGS.get(tag, tag)
                    if decoded == "Orientation":
                        return value
        except Exception:
            pass
        return 1


    def apply_exif_orientation(self, img):
        orientation = self.get_image_orientation(img)
        transforms = {
            2: Image.FLIP_LEFT_RIGHT,
            3: Image.ROTATE_180,
            4: Image.FLIP_TOP_BOTTOM,
            5: lambda i: i.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_270),
            6: Image.ROTATE_270,
            7: lambda i: i.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_90),
            8: Image.ROTATE_90
        }
        if orientation in transforms:
            if callable(transforms[orientation]):
                return transforms[orientation](img)
            else:
                return img.transpose(transforms[orientation])
        return img


    def plot_circle_on_image_fixed(self, image_path, points):
        """拟合圆并返回圆心坐标和半径"""
        try:
            img = Image.open(image_path)
            img_corrected = self.apply_exif_orientation(img)
            # 不需要转 numpy 也可以拟合，只要 points 坐标系和图片一致
            # 原逻辑中 points 是基于校正后的视觉坐标，这里直接拟合
            center_x, center_y, radius = self.fit_circle(points)
            return center_x, center_y, radius
        except Exception as e:
            logger.error(f"Error in plot_circle_on_image_fixed: {e}")
            raise


    def Extract_dial(self, img, cx, cy, r, wide):
        """提取表盘区域掩膜"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask_circle = np.zeros_like(gray, dtype=np.uint8)

        # 绘制圆环
        cv2.circle(mask_circle, (int(cx), int(cy)), int(r + wide * 3 / 5), 255, -1)
        cv2.circle(mask_circle, (int(cx), int(cy)), int(r - wide / 3), 0, -1)

        _, mask_dark = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        mask_needle = cv2.bitwise_and(mask_dark, mask_circle)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask_needle = cv2.morphologyEx(mask_needle, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask_needle = cv2.morphologyEx(mask_needle, cv2.MORPH_OPEN, kernel, iterations=1)

        return mask_needle


    def angle_with_y_axis(self, A, B):
        """计算连线与 Y 轴夹角"""
        x1, y1 = A
        x2, y2 = B
        dx = x2 - x1
        dy = y2 - y1
        angle_rad = math.atan2(abs(dx), abs(dy))
        return math.degrees(angle_rad)


    def angle_at_A(self, A, B, C, return_acute=True):
        """计算 ∠BAC"""
        A, B, C = np.array(A), np.array(B), np.array(C)
        AB = B - A
        AC = C - A

        norm_AB = np.linalg.norm(AB)
        norm_AC = np.linalg.norm(AC)

        if norm_AB == 0 or norm_AC == 0:
            return 90.0  # 避免除零错误，返回一个安全值

        cos_theta = np.dot(AB, AC) / (norm_AB * norm_AC)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        theta_deg = np.degrees(np.arccos(cos_theta))

        if return_acute:
            theta_deg = min(theta_deg, 180 - theta_deg)
        return theta_deg


    def Detect_contours(self, mask_needle, r, center_coords):
        """检测指针轮廓"""
        contours, _ = cv2.findContours(mask_needle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        line_all = []
        Vertex_all = []
        area_per_all = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h == 0: continue
            area_per = area / (w * h)

            Vertex_1 = (x, y)
            Vertex_2 = (x + w, y)
            Vertex_3 = (x + w, y + h)
            Vertex_4 = (x, y + h)
            Vertex_center = (x + w / 2, y + h / 2)

            line_all.append(math.sqrt(w * w + h * h))
            Vertex_all.append([Vertex_1, Vertex_2, Vertex_3, Vertex_4, Vertex_center])
            area_per_all.append(area_per)

        line_all_copy = line_all.copy()
        line_all.sort(reverse=True)

        pointer_all = [p for p in line_all if p <= r * 0.4]

        needle_contour = None

        for contour in pointer_all:
            idx = line_all_copy.index(contour)
            cnt = contours[idx]
            centroid = np.mean(cnt, axis=(0, 1))
            area_per = area_per_all[idx]

            A = (center_coords[0],center_coords[1])
            B = (centroid[0], centroid[1])
            angle = self.angle_with_y_axis(A, B)

            points = Vertex_all[idx][:4]
            E = (center_coords[0],center_coords[1])

            distances = [math.hypot(p[0] - E[0], p[1] - E[1]) for p in points]
            idx_min = distances.index(min(distances))
            idx_max = distances.index(max(distances))

            farthest_point = points[idx_max]
            Vertex_center = Vertex_all[idx][4]

            angle_jiao = self.angle_at_A(list(farthest_point), list(Vertex_center), [center_coords[0],center_coords[1]])

            # 筛选逻辑
            if centroid[1] > center_coords[1] and angle <= 15:
                continue
            elif angle_jiao > 20:
                continue
            elif area_per < 0.35:
                continue
            else:
                needle_contour = cnt
                break

        if needle_contour is None:
            # 如果没有找到符合条件的，返回第一个最大的候选或者 None，这里为了鲁棒性返回 None
            # 原代码似乎假设一定能找到，这里如果找不到返回 None 由上层处理
            return None

        return needle_contour


    def get_dominant_non_background_color(self, color_counter):
        sorted_colors = color_counter.most_common()
        if not sorted_colors:
            return 'unknown'

        all_bg = all(color in ('black', 'white') for color, _ in sorted_colors)
        if all_bg:
            return sorted_colors[0][0]

        for color, count in sorted_colors:
            if color not in ('black', 'white'):
                return color
        return sorted_colors[0][0]


    def get_pointer_color_and_draw(self, img_path, contour, center=None):
        if contour is None:
            return None, 'unknown', (0, 0)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        h, w = img.shape[:2]
        cx, cy = center if center else (w // 2, h // 2)

        points = contour.reshape(-1, 2).astype(np.float32)
        vecs = points - np.array([cx, cy])
        distances = np.linalg.norm(vecs, axis=1)

        if len(distances) == 0:
            return img, 'unknown', (0, 0)

        farthest_idx = np.argmax(distances)
        current_dist = distances[farthest_idx]

        if current_dist == 0:
            return img, 'unknown', (0, 0)

        extend_factor = 1.1
        radius = int(current_dist * extend_factor)
        unit_direction = vecs[farthest_idx] / current_dist

        tip_x = cx + unit_direction[0] * radius
        tip_y = cy + unit_direction[1] * radius

        mask = np.zeros((h, w), dtype=np.uint8)
        # 确保坐标在图像范围内
        tip_x_clipped = int(np.clip(tip_x, 0, w - 1))
        tip_y_clipped = int(np.clip(tip_y, 0, h - 1))

        cv2.circle(mask, (tip_x_clipped, tip_y_clipped), 15, 255, -1)
        y_coords, x_coords = np.where(mask == 255)

        if len(y_coords) == 0:
            return img, 'unknown', (tip_x, tip_y)

        bgr_pixels = img[y_coords, x_coords]

        def classify(bgr):
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            h_val, s_val, v_val = hsv
            if s_val < 30: return 'black'
            if (h_val <= 12 or h_val >= 165):
                return 'red'
            elif 20 <= h_val <= 35:
                return 'yellow'
            elif 50 <= h_val <= 120:
                return 'green'
            else:
                return 'white'

        colors = [classify(bgr) for bgr in bgr_pixels]
        color = self.get_dominant_non_background_color(Counter(colors))

        return img, color, (tip_x, tip_y)


    # =========================
    # 调用 GetCharacter.py (完全模仿 Temperature.py)
    # =========================
    def GetCharacters(self, image_path: str, time_str: str) -> int:
        task_type = "PressureGaugeNeedle"
        image_path = os.path.abspath(image_path)

        #采用类调用的方式
        try:
            success = ocr_manager.run_ocr(task_type, image_path, time_str)
            if success:
                return 1
            else:
                return 0
        except Exception as e:
            logger.error(f"OCR error:{e}")
            return 0


        cmd = ["python", "GetCharacter.py", task_type, image_path, time_str]
        env = os.environ.copy()
        env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

        try:
            ret = subprocess.run(
                cmd,
                cwd=COMMON_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60
            )
        except Exception as e:
            logger.error(f"GetCharacter subprocess error: {e}")
            return 0

        prefix = os.path.splitext(os.path.basename(image_path))[0]
        result_dir = os.path.join(PROJECT_ROOT, "results", "PressureGaugeNeedle", time_str, prefix, f"{prefix}_RegResult")

        if ret.returncode != 0:
            logger.error(f"GetCharacter failed | stdout={ret.stdout} | stderr={ret.stderr}")
            return 0

        if not os.path.isdir(result_dir):
            logger.error(f"GetCharacter output dir not found: {result_dir}")
            return 0

        return 1


    # =========================
    # 主逻辑入口
    # =========================
    def process_single(self, image_path: str, time_str: str) -> dict:
        # 1. 调用子进程 OCR (直接传原图路径)
        if self.GetCharacters(image_path, time_str) == 1:
            prefix = os.path.splitext(os.path.basename(image_path))[0]
            json_path = os.path.join(PROJECT_ROOT, "results", "PressureGaugeNeedle", time_str, prefix,
                                    f"{prefix}_RegResult", f"{prefix}_result.json")

            if not os.path.exists(json_path):
                return {"success": False, "result": [], "error_message": "Result JSON not found"}

            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    ocr_data = json.load(f)

                rec_texts, dt_polys = [], []
                if isinstance(ocr_data, list) and len(ocr_data) > 0:
                    page_res = ocr_data[0]
                    if isinstance(page_res, dict):
                        rec_texts = page_res.get('rec_texts', [])
                        dt_polys = page_res.get('dt_polys', [])
                elif isinstance(ocr_data, dict):
                    rec_texts = ocr_data.get('rec_texts', [])
                    dt_polys = ocr_data.get('dt_polys', [])

                if not rec_texts:
                    return {"success": False, "result": [], "error_message": "OCR returned empty text"}

                words_infor = [{'rec_texts': rec_texts, 'dt_polys': dt_polys}]

                # 2. 读取图片进行几何计算
                img = cv2.imread(image_path)
                if img is None:
                    return {"success": False, "result": [], "error_message": "Cannot read image"}

                # 3. 执行几何逻辑
                num_all, word_zuobiao_all = self.find_num_zuobiao(words_infor)
                if len(num_all) < 3:
                    return {"success": False, "result": [], "error_message": f"识别到 {len(num_all)} 个数字，不足 3 个"}

                centers = np.array([np.mean(rect, axis=0) for rect in word_zuobiao_all])
                points = [tuple(centers[0]), tuple(centers[1]), tuple(centers[2])]
                cx, cy, r = self.plot_circle_on_image_fixed(image_path, points)
                wide = word_zuobiao_all[0][2][1] - word_zuobiao_all[0][1][1]

                mask_needle = self.Extract_dial(img, cx, cy, r, wide)
                contour = self.Detect_contours(mask_needle, r, (cx, cy))
                if contour is None:
                    return {"success": False, "result": [], "error_message": "No pointer contour found"}

                _, color, pos = self.get_pointer_color_and_draw(image_path, contour, (cx, cy))

                return {
                    "success": True,
                    "result": {
                        "color": color,
                        # "center": [float(cx), float(cy)],
                        # "radius": float(r),
                        # "detected_numbers": num_all,
                        # "pointer_tip": [float(pos[0]), float(pos[1])]
                    },
                    "error_message": None
                }

            except Exception as e:
                logger.exception(f"Processing error: {e}")
                return {"success": False, "result": [], "error_message": str(e)}
        else:
            return {"success": False, "result": [], "error_message": "OCR subprocess failed"}


    def process(self, input_path: str) -> dict:
        time_str = str(time.time_ns() // 1_000_000)
        result = self.process_single(input_path, time_str)
        gc.collect()
        return result