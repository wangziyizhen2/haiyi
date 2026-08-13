import os
import logging
import json
import time
from datetime import datetime
import math
import numpy as np
from services.BaseTask.BaseTask import BaseTask
from common.OCRProcessor import ocr_manager
#from common.YellowRegionProcessor import yellow_manager
from common.TimerProcessor import timer_manager

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")

logger = logging.getLogger("gpro7")

POLE_WORDS = ["10kv", "10kV", "公变"]
SWITCH_WORDS = ["开关", "刀闸", "号", "线"]
BLOCK_WORDS = ["禁止", "攀登", "中国南方电网", "热线", "公司"]

class PoleSwitch(BaseTask):
    def _save_result_json(self, img_root, result_obj):
        os.makedirs(img_root, exist_ok=True)
        out_path = os.path.join(img_root, "result.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, ensure_ascii=False, indent=2)

        logger.debug(f"Result saved to: {out_path}")

    def GetResults(self, image_name: str, time_str):
        CURRENT_FILE = os.path.abspath(__file__)
        DEVICE_DIR = os.path.dirname(CURRENT_FILE)
        TYPE_DIR = os.path.dirname(DEVICE_DIR)
        PROJECT_ROOT = os.path.dirname(TYPE_DIR)

        img_root = os.path.join(
            PROJECT_ROOT,
            "results",
            "PoleSwitch",
            time_str,
            image_name
        )

        ocr_json = os.path.join(
            img_root,
            f"{image_name}_RegResult",
            f"{image_name}_result.json"
        )

        if not os.path.isfile(ocr_json):
            logger.error(f"OCR json not found: {ocr_json}")
            return {
                "success": False,
                "result": [],
                "error_message": "OCR json not found"
            }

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

            data_map[count].append(single_text)     # 0: 文本
            data_map[count].append(average_x)       # 1: 中心点x坐标
            data_map[count].append(average_y)       # 2: 中心点y坐标
            width = math.sqrt((array_poly[1][0] - array_poly[0][0])**2 + (array_poly[1][1] - array_poly[0][1])**2)
            height = math.sqrt((array_poly[3][0] - array_poly[0][0])**2 + (array_poly[3][1] - array_poly[0][1])**2)
            data_map[count].append(width)           # 3: 宽
            data_map[count].append(height)          # 4: 高
            data_map[count].append(single_score)    # 5: 置信度
            if single_score < 0.7:
                data_map[count].append(1)  # 不处理
                logger.error(f"跳过低分字段: {single_text} ({single_score})")
            else:
                data_map[count].append(0)  # 待处理
            count += 1

        all_results = []

        #或许paddleocr-v5和paddleocr-vl的结果并不通用, 虽然算法逻辑相同, 但是需要区分处理. 使用v5/vl可以在配置文件中控制
        #遍历n*n次,第一次找到电线杆,第二次遍历n找其他合适的字段
        all_results = []
        tem_results = []
        tem_distances = []  #记录可能存在一个内容框的所有文字的距离信息(中心点坐标,宽高), 用于后续判断是否满足条件
        for i in range(count):  #找 电线杆比如10kv
            words = data_map[i][0]
            if  data_map[i][6] == 1: #已处理或者不处理的标记
                continue

            if any(pole_word in words.lower() for pole_word in POLE_WORDS):  #找到10kv电线杆
                tem_results.append(words)
                data_map[i][6] = 1  # 标记为已处理
                tem_x = data_map[i][1]
                tem_y = data_map[i][2]
                tem_width = data_map[i][3]
                tem_height = data_map[i][4]
                tem_distances.append([words, tem_x, tem_y, tem_width, tem_height]) ##中心点xy坐标

            if len(tem_results) == 0:
                continue
            j = 0
            while j < count: #遍历所有字段, 可能遍历多次
                if data_map[j][6] == 1:
                    j += 1
                    continue
                if any(block_word in data_map[j][0].lower() for block_word in BLOCK_WORDS):  #屏蔽
                    data_map[j][6] = 1  # 标记为已处理
                    logger.debug(f"跳过屏蔽字段: {data_map[j][0]}")
                    j += 1
                    continue
                if (len(data_map[j][0]) <= 1): #单字符的字段, 可能是断行的开关的一部分, 不处理
                    j += 1
                    continue
                if any(pole_word in data_map[j][0].lower() for pole_word in POLE_WORDS):#遇到第二个开头字段, 跳过
                    j += 1
                    continue

                #识别到10kv电线杆之后,开始遍历所有,找到可能存在与一行的内容, 比如 10kvAB线, 可能被识别为两个内容10kv 和 AB线
                m = 0
                while m < len(tem_distances):   #遍历所有可能在同一铭牌中的内容
                    #上下距离
                    y1 = tem_distances[m][2]
                    y2 = data_map[j][2]
                    h1 = tem_distances[m][4]
                    h2 = data_map[j][4]
                    vertical_gap = abs(y1 - y2) - (h1 + h2) / 2

                    #左右距离
                    x1 = tem_distances[m][1]
                    x2 = data_map[j][1]
                    w1 = tem_distances[m][3]
                    w2 = data_map[j][3]
                    horizontal_gap = abs(x1 - x2) - (w1 + w2)/2

                    #上下重合 左右距离合适,则认为是同一行内容
                    c1_vertical_gap = -20
                    c1_horizontal_gap = 0.5 * max(w1, w2)
                    c2_vertical_gap = 0.63 * min(h1, h2)
                    condition1 = vertical_gap < c1_vertical_gap and horizontal_gap <= c1_horizontal_gap
                    if condition1:
                        try:
                            index = tem_results.index(tem_distances[m][0])
                        except ValueError:
                            index = len(tem_results)
                        tem_results.insert(index+1, data_map[j][0]) #将这个内容插入到合并后的内容后面, 以防止有遗漏的内容没有被处理到
                        data_map[j][6] = 1  # 标记为已处理
                        tem_distances.insert(index+1, [data_map[j][0], x2, y2, w2, h2]) ##中心点xy坐标 宽高
                        logger.debug(f">>>condition 1 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]} and vertical_gap is {vertical_gap} and horizontal_gap is {horizontal_gap}")
                        #为了防止有遗漏,再次从初始位置开始遍历
                        j = 0
                        break
                    '''
                    if vertical_gap and horizontal_gap > c1_horizontal_gap:
                        logger.debug(f"condition 1.1 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]}")
                    if not vertical_gap and horizontal_gap <= c1_horizontal_gap:
                        logger.debug(f"condition 1.2 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]}")
                    '''

                    #上下不重合 左右距离合适,则认为是上下行内容
                    condition2 = vertical_gap <= c2_vertical_gap and horizontal_gap <= c1_horizontal_gap
                    if condition2:
                        logger.debug(f">>>condition 2 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]}")
                        tem_results.append(data_map[j][0])
                        data_map[j][6] = 1  # 标记为已处理
                        tem_distances.append([data_map[j][0], x2, y2, w2, h2]) ##中心点xy坐标 宽高
                        #为了防止有遗漏,再次从初始位置开始遍历
                        j = 0
                        break
                    
                    '''
                    if vertical_gap > c2_vertical_gap and horizontal_gap <= c1_horizontal_gap:
                        print(f"condition 2.1 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]} ")
                        print(f"condition 2.1 and vertical_gap is {vertical_gap} and c2_vertical_gap is {c2_vertical_gap} ")
                        print(f"condition 2.1 and horizontal_gap is {horizontal_gap} and c1_horizontal_gap is {c1_horizontal_gap} ")
                    if vertical_gap <= c2_vertical_gap and horizontal_gap > c1_horizontal_gap:
                        print(f"condition 2.2 and 1 is {tem_distances[m][0]} 2 now is {data_map[j][0]}")
                    '''

                    if not condition1 and not condition2:
                        m += 1
                j += 1

            if len(tem_results) <= 1:
                #说明只找到电线杆,没找到开关
                tem_results = []
                tem_distances = []
                continue
            else:
                #说明找到了电线杆和开关,或者电线杆和开关和其他文字
                result_merged = "\n".join(tem_results)
                all_results.append(result_merged)
                tem_results = []
                tem_distances = []

        if len(all_results) == 0:
            final_result = \
            {
                    "success": True,
                    "result": [],
                    "error_message": "No valid text found"
            }
        else:
            final_result = \
            {
                    "success": True,
                    "result": all_results,
                    "error_message": ""
            }
        
        self._save_result_json(img_root, final_result)
        return final_result

    def handle(self, img_path: str, time_str) -> dict:
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        #调用识别
        timer_manager.start("PoleSwitch_OCR")
        if ocr_manager.run_ocr("PoleSwitch", img_path, time_str) != True:
            return {
                    "success": False,
                    "error_message":"Ocr failed"
            }
        timer_manager.end("PoleSwitch_OCR")
        
        return self.GetResults(img_name, time_str)

    def process(self, input_path: str) -> dict:
        result = {}

        #使用 time_ns() 并转换为毫秒
        timestamp_ms = time.time_ns() // 1_000_000
        time_str = str(timestamp_ms)

        img_path = input_path
        result = self.handle(img_path, time_str)

        del_root = os.path.join(
            PROJECT_ROOT,
            "results",
            "PoleSwitch",
            time_str
        )
        self.register_del_path(del_root)
        
        return result