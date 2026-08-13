import os
import logging
import json
import time
from datetime import datetime
import numpy as np
from services.BaseTask.BaseTask import BaseTask
from common.OCRProcessor import ocr_manager
from common.YellowRegionProcessor import yellow_manager
from common.TimerProcessor import timer_manager

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))           # .../services/DeviceName
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))      # .../project
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")                 # .../project/common

logger = logging.getLogger("gpro7")
# =========================
# 公共函数：GetYellowRegion
# =========================
class DeviceName(BaseTask):
    def __init__(self):
        super().__init__()

    def GetYellowRegion(self, image_path: str, time_str) -> tuple[int, np.ndarray]:
        image_path = os.path.abspath(image_path)

        out_root = os.path.join(PROJECT_ROOT, "results", "DeviceName", time_str)
        os.makedirs(out_root, exist_ok=True)
        self.register_del_path(out_root)

        success, yellow_roi_arr = yellow_manager.extract_yellow_to_ndarray(image_path, time_str)

        if success == True:
            return 1,yellow_roi_arr
        else:
            return 0,None

    def GetResults(self, image_name: str, time_str):
        CURRENT_FILE = os.path.abspath(__file__)
        DEVICE_DIR = os.path.dirname(CURRENT_FILE)
        TYPE_DIR = os.path.dirname(DEVICE_DIR)
        PROJECT_ROOT = os.path.dirname(TYPE_DIR)

        img_root = os.path.join(
            PROJECT_ROOT,
            "results",
            "DeviceName",
            time_str,
            image_name
        )
        
        #ocr_json = os.path.join(
        #    img_root,
        #    f"{image_name}_YellowOnlyRegResult",
        #    f"{image_name}_YellowOnly_result.json"
        #)

        ocr_json = os.path.join(
            img_root,
            f"{image_name}_RegResult",
            f"{image_name}_result.json"
        )

        if not os.path.isfile(ocr_json):
            logger.error(f"OCR json not found: {ocr_json}")
            result = {
                "success": False,
                "result": [],
                "error_message": "OCR json not found"
            }
            self._save_result_json(img_root, result)
            return result

        with open(ocr_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        texts = data["rec_texts"]
        scores = data["rec_scores"]
        polys = data["rec_polys"]

        data_map = {}
        count = 0

        # ========= 1. 构建 data_map =========
        for text in texts:
            data_map[count] = []

            single_text = text
            single_score = scores[count]
            array_poly = polys[count]

            xs = [p[0] for p in array_poly]
            ys = [p[1] for p in array_poly]
            average_x = sum(xs) / 4
            average_y = sum(ys) / 4

            data_map[count].append(single_text)              # 0: 文本
            data_map[count].append([average_x, average_y])   # 1: 中心点
            data_map[count].append(single_score)             # 2: 置信度
            if single_score < 0.9:
                data_map[count].append(1)  # 3: 不处理
                logger.error(f"Low score skip: {single_text} ({single_score})")
            else:
                data_map[count].append(0)  # 待处理
            count += 1

        all_results = []

        # ========= 2. 做 X 对齐 + Y 连通聚类 =========
        for key, value in data_map.items():
            need_handle = value[3]
            if need_handle == 1:
                continue

            text = value[0]
            poly = value[1]
            x = poly[0]
            y = poly[1]

            result_array = [text]
            y_array = [y]

            for key2, value2 in data_map.items():
                if value2[3] == 1:
                    continue

                text2 = value2[0]
                if text2 == text:
                    continue

                poly2 = value2[1]
                x2 = poly2[0]
                y2 = poly2[1]

                x_diff = abs(x - x2)
                is_join = 0
                if x_diff < 110: #预估数值,或许会调整
                    for each_y in y_array:
                        y_diff = abs(each_y - y2)
                        if y_diff < 100:#预估数值,或许会调整
                            is_join = 1
                            break

                if is_join == 1:
                    y_array.append(y2)
                    result_array.append(text2)
                    value2[3] = 1  # 标记为已处理

            value[3] = 1

            # 多行结果用 \n 拼接
            merged = "\n".join(result_array)
            all_results.append(merged)

        final_result = \
        {
                "success": True,
                #"image": img_path,
                "result": all_results,
                "error_message": ""
        }

        #final_result = \
        #{
        #    image_name: 
        #    {
        #        "success": True,
        #        #"image": img_path,
        #        "result": all_results,
        #        "error_message": ""
        #    }
        #}
        
        self._save_result_json(img_root, final_result)
        return final_result


    # ===============================
    # 写 result.json
    # ===============================
    def _save_result_json(self, img_root, result_obj):
        os.makedirs(img_root, exist_ok=True)
        out_path = os.path.join(img_root, "result.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, ensure_ascii=False, indent=2)

        logger.debug(f"Result saved to: {out_path}")


    # =========================
    # 公共函数：GetCharacters
    # =========================
    def GetCharacters(self, yellow_path: str, time_str) -> int:
        task_type = "DeviceName"
        yellow_path = os.path.abspath(yellow_path)

        try:
            success = ocr_manager.run_ocr_from_memory(task_type, yellow_path, time_str)
            if success:
                return 1
            else:
                return 0
        except Exception as e:
            logger.error(f"OCR error:{e}")
            return 0

    def handle(self, img_path: str, time_str) -> dict:
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        # === 1. Yellow ===
        yellow_result, yellow_roi_arr = self.GetYellowRegion(img_path, time_str)
        if yellow_result == 1:
            #==2. OCR==
            timer_manager.start("OCR")
            if ocr_manager.run_ocr_from_memory("DeviceName", yellow_roi_arr, img_path, time_str) == True:
                timer_manager.end("OCR")
                return self.GetResults(img_name, time_str)
            else:
                return {
                        "success": False,
                        "image": img_path,
                        "result": [],
                        "error_message": "OCR failed"
                }
        else:
            #返回处理无效的json
            return {
                    "success": False,
                    "image": img_path,
                    "result": [],
                    "error_message": "Yellow Region failed"
            }

    def process(self, input_path: str) -> dict:
        result = {}

        #使用 time_ns() 并转换为毫秒
        timestamp_ms = time.time_ns() // 1_000_000
        time_str = str(timestamp_ms)

        img_path = input_path
        result = self.handle(img_path, time_str)
        
        return result