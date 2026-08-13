# /data/gjs/guizhou/project/type/Temperature/Temperature.py

import os
import json
import re
import logging
import sys
import traceback
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from services.BaseTask.BaseTask import BaseTask
from common.OCRProcessor import ocr_manager
import subprocess
import time

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))           # .../services/Temperature
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))      # .../project
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")                 # .../project/common


# ===========================
# 初始化日志（与 main.py 共用）
# ===========================
logger = logging.getLogger("gpro7")


# =========================
# 公共函数：GetCharacters
# =========================
class Temperature(BaseTask):
    def GetCharacters(self, image_path: str, time) -> int:
        task_type = "Temperature"
        image_path = os.path.abspath(image_path)

        try:
            success = ocr_manager.run_ocr(task_type, image_path, time)
            if success:
                return 1
            else:
                return 0
        except Exception as e:
            logger.error(f"OCR error:{e}")
            return 0


    def clean_temperature_strings(self, temp_list: List[str]) -> List[str]:
        result = []
        for s in temp_list:
            if '00' in s:
                continue
            match = re.fullmatch(r'(-?)0+(\d+\.?\d*)', s)
            if match:
                sign, num_part = match.groups()
                result.append(sign + num_part)
            else:
                result.append(s)
        return result


    def is_valid_number(self, text: str) -> bool:
        cleaned = re.sub(r'[^0-9.]', '', text)
        return bool(re.fullmatch(r'\d+\.?\d*', cleaned))


    def extract_numeric_part(self, text: str) -> str:
        return re.sub(r'[^0-9.]', '', text)


    def process_t610_case(self, items: List[Dict], t610_box: Tuple[int, int]) -> Optional[str]:
        logger.error(f"gjs test --> t610_box is {t610_box}")
        t610_x, t610_y = t610_box
        candidates = []
        x_coords = []
        for item in items['rec_texts']:
            if item == "T610":
                continue
            text = self.extract_numeric_part(item)
            if not self.is_valid_number(text):
                continue
            if text.startswith('.') or text.endswith('.'):
                continue

            coords = items['rec_polys'][items['rec_texts'].index(item)]
            min_x = min(pt[0] for pt in coords)     #gjs备注：去掉item()方法
            min_y = min(pt[1] for pt in coords)     #gjs备注：去掉item()方法

            if min_x < t610_x and min_y > t610_y:
                candidates.append(text)
                x_coords.append(min_x)

        if not candidates:
            return None
        if len(candidates) > 1:
            target_index = x_coords.index(min(x_coords))
            return candidates[target_index]
        return candidates[0]


    def process_flir_case(self, items: List[Dict], flir_box: Tuple[int, int]) -> Optional[str]:
        flir_x, flir_y = flir_box
        candidates = []
        x_coords = []

        for item in items['rec_texts']:
            if "FLIR" in item or "FLR" in item or "FUR" in item:
                continue
            num_text = self.extract_numeric_part(item)
            if not self.is_valid_number(num_text):
                continue
            if num_text.startswith('.') or num_text.endswith('.'):
                continue

            coords = items['rec_polys'][items['rec_texts'].index(item)]
            min_x = min(pt[0] for pt in coords)
            min_y = min(pt[1] for pt in coords)

            if min_y < flir_y:
                candidates.append(num_text)
                x_coords.append(min_x)

        if not candidates:
            return None
        if len(candidates) > 1:
            target_index = x_coords.index(min(x_coords))
            return candidates[target_index]
        return candidates[0]


    def process_zb_screen_case(self, items: List[Dict]) -> List[str]:
        raw_numbers = []
        for item in items['rec_texts']:
            if re.fullmatch(r'-?\d+\.?\d*', item):
                if not (item.startswith('.') or item.endswith('.')):
                    raw_numbers.append(item)

        filtered = []
        for n in raw_numbers:
            if '.' in n:
                if 3 <= len(n) < 5:
                    filtered.append(n)
                elif len(n) == 5 and not n.startswith('8'):
                    filtered.append(n)
                elif len(n) == 5:
                    filtered.append(n[1:])
            else:
                if len(n) >= 2:
                    n_with_point = n[:-1] + '.' + n[-1]
                    if 3 <= len(n_with_point) < 5:
                        filtered.append(n_with_point)
                    elif len(n_with_point) == 5 and not n_with_point.startswith('8'):
                        filtered.append(n_with_point)
                    elif len(n_with_point) == 5:
                        filtered.append(n_with_point[1:])
        return self.clean_temperature_strings(filtered)


    def process_generic_case(self, items: List[Dict]) -> List[str]:
        temps = []
        for item in items['rec_texts']:
            if item.endswith(('C', '\u2103')):
                temps.append(item[:-1])
        return temps


    def extract_single_result(self, ocr_result) -> Dict[str, Any]:
        #items = ocr_result

        with open(ocr_result, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data

        has_t610 = any(item == "T610" for item in items['rec_texts'])
        has_flir = any("FLIR" in item or "FLR" in item or "FUR" in item for item in items['rec_texts'])
        has_zb = any("主变测控屏" in item for item in items['rec_texts'])

        result = None
        success = False

        if has_t610:
            t610_box = None
            for item in items['rec_texts']:
                if item == "T610":
                    t610_box = tuple(items['rec_polys'][items['rec_texts'].index(item)][0])
                    break
            if t610_box:
                temp = self.process_t610_case(items, t610_box)
                result = [temp] if temp is not None else []
                success = len(result) > 0

        elif has_flir:
            flir_box = None
            for item in items['rec_texts']:
                if "FLIR" in item or "FLR" in item or "FUR" in item:
                    flir_box = tuple(items['rec_polys'][items['rec_texts'].index(item)][0])  # 返回元组
                    break
            if flir_box:
                temp = self.process_flir_case(items, flir_box)
                result = [temp] if temp is not None else []
                success = len(result) > 0

        elif has_zb:
            result_list = self.process_zb_screen_case(items)
            result = result_list if result_list else []
            success = bool(result)

        else:
            result = self.process_generic_case(items)
            success = bool(result)

        error_message = None if success else "No valid recognition results"

        return {
            "success": success,
            "result": result,
            "error_message": error_message
        }

    def process_single(self, image_path: str, time_str: str) -> Dict[str, Any]:
        if self.GetCharacters(image_path, time_str) == 1:
            prefix = os.path.splitext(os.path.basename(image_path))[0]
            ocr_result = os.path.join(PROJECT_ROOT, "results", "Temperature", time_str, prefix, f"{prefix}_RegResult", f"{prefix}_result.json")
            return self.extract_single_result(ocr_result)
        else:
            return {
                    "success": False,
                    #"image": img_path,
                    "result": [],
                    "error_message": "OCR failed"
            }

        #filename = os.path.basename(image_path)
        #ocr_result = ocr.ocr(img=image_path)
        #output = extract_single_result(ocr_result)
        #return {filename: output}


    #def process_all(dir_path: str) -> Dict[str, Any]:
    #    all_results = {}
    #    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    #    for filename in os.listdir(dir_path):
    #        if os.path.splitext(filename)[1].lower() in valid_extensions:
    #            image_path = os.path.join(dir_path, filename)
    #            logger.debug(f"Processing: {filename}")
    #            ocr_result = ocr.ocr(img=image_path)
    #            output = extract_single_result(ocr_result)
    #            all_results[filename] = output
    #    return all_results
    #
    #def process_single(img_path: str, time) -> dict:
    #    img_name = os.path.basename(img_path)
    #
    #    output_path = '/data/gjs/project/guizhou/results/Temperature/new_results/result.txt'
    #    # output_path = r"C:\Users\xxz\wenduceshi.txt"
    #
    #    try:
    #        if mode == "single":
    #            results = process_single(target)
    #        else:
    #            results = process_all(target)
    #
    #        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    #
    #        with open(output_path, 'w', encoding='utf-8') as f:
    #            json.dump(results, f, ensure_ascii=False, indent=2)
    #        logger.debug(f"✅ Results saved to: {output_path}")
    #        return results
    #
    #    except Exception:
    #        _log_exception(f"run mode={mode} target={target}")
    #        raise


    def process(self, input_path: str) -> dict:
        result = {}
        
        #使用 time_ns() 并转换为毫秒
        timestamp_ms = time.time_ns() // 1_000_000
        time_str = str(timestamp_ms)
        logger.debug(time_str)

        img_path = input_path
        result = self.process_single(img_path, time_str)
        return result

    '''
    if __name__ == "__main__":
        if len(sys.argv) != 4:
            logger.debug("Usage: python Temperature.py Temperature [all|single] <path>")
            sys.exit(1)

        task_type = sys.argv[1]
        mode = sys.argv[2]
        path = sys.argv[3]

        if task_type != "Temperature":
            logger.debug("Only support task type: Temperature")
            sys.exit(1)

        if mode not in ("all", "single"):
            logger.debug("Mode must be 'all' or 'single'")
            sys.exit(1)

        if not os.path.exists(path):
            logger.debug(f"Path does not exist: {path}")
            sys.exit(1)

        run(mode, path, output_file)
    '''