import os
import logging
import json
import time
import requests
from datetime import datetime
import numpy as np
import zipfile
from services.BaseTask.BaseTask import BaseTask
import services.AgentPrompt.AgentPrompt as AgentPrompt
from common.OCRProcessor import ocr_manager
from common.YoloProcessor import gx_pn_yolo_manager
from common.TimerProcessor import timer_manager
from common.ConfigProcessor import config_manager
import httpx
from openai import OpenAI
from openai import APITimeoutError, APIConnectionError
from collections import Counter

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")

logger = logging.getLogger("gpro7")
# =========================
# 公共函数：GetYellowRegion
# =========================
class PoleDeviceSN(BaseTask):
    def __init__(self, sub_task_type):
        super().__init__()
        self.sub_task_type = sub_task_type
        self.text_list = []
        self.agent_text_list = []
        self.result_text_list = []

    def _save_result_json(self, img_root, result_obj):
        os.makedirs(img_root, exist_ok=True)
        out_path = os.path.join(img_root, "result.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, ensure_ascii=False, indent=2)

        logger.debug(f"Result saved to: {out_path}")
        
    def get_text_from_ocr(self, ocr_json_path) -> int:
        #获取文本识别结果
        if not os.path.exists(ocr_json_path):
            logger.warning(f"ocr_json_path not found: {ocr_json_path}")
            return 0
        
        #获取json内容
        with open(ocr_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rec_texts = data["rec_texts"]
        self.text_list.append(rec_texts)
        return 1
    
    def agent_process(self):
        formatted_batch = [
            {"id": f"item_{idx}", "text": text}
            for idx, text in enumerate(self.text_list)
        ]
        input_json_str = json.dumps(formatted_batch, ensure_ascii=False)

        #调用qwen2.5接口进行处理，得到结果后写入json
        if config_manager.local_model["model_url"] and config_manager.local_model["model_name"]:
            timer_manager.start("Transformer_VLLM")

        try:
            timeout = httpx.Timeout(240.0)

            client = OpenAI(
                base_url=config_manager.local_model["model_url"],
                api_key="EMPTY",
                timeout=timeout,
                max_retries=0
            )

            system_content = AgentPrompt.PoleDeviceSNContent
            
            response = client.chat.completions.create(
                model=config_manager.local_model["model_name"],
                messages=[
                    {
                        "role": "system",
                        "content": system_content
                    },
                    {
                        "role": "user",
                        "content": f"请处理以下这批实际任务数据：\n{input_json_str},\
                        【警告：执行效率要求】你的思考过程必须极其简短高效！想清楚逻辑后立刻输出 JSON。绝对禁止在思考过程中反复核对、二次检查或输出废话。直接给最终结果！",
                        
                    }
                ],
                max_tokens=4096,
                #response_format={ "type": "json_object" }, # 强制输出合法 JSON
                temperature=0.0,                            # 提取任务必须用 0.0，拒绝任何随机发散
                #stream=True
            )
            
            # 4. 解析结果
            result_text = response.choices[0].message.content
            finish_reason = response.choices[0].finish_reason

            if "</think>" in result_text:
                clean_text = result_text.split("</think>")[-1]
            else:
                clean_text = result_text

            if "```json" in clean_text:
                clean_text = clean_text.split("```json")[1]
            if "```" in clean_text:
                clean_text = clean_text.split("```json")[0]

            clean_text = clean_text.strip()

            try:
                structured_data = json.loads(clean_text) # 验证是否为合法 JSON
                structured_results = structured_data.get("results", [])

                self.result_text_list = structured_results

                return True

                #遍历json数组
                for item in structured_results:
                    id = item.get("id", "")
                    line_name = item.get("line_name", "")
                    is_pole = item.get("is_pole", False)
                    category = item.get("category", "")
                    pole_sn = item.get("pole_sn", "")
                    device_sn = item.get("device_sn", "")

                    if self.sub_task_type == "PoleSN":
                        #杆塔编号的判断
                        if is_pole == True and category == "pole":
                            self.agent_text_list.append(f"{pole_number.replace(' ', '')}")
                    elif self.sub_task_type == "DeviceSN":
                        #开关、刀闸等的判断
                        if is_pole == False and category == "device":
                            self.agent_text_list.append(f"{equipment_name.replace(' ', '')}")
                    #if is_pole == False:
                    #    logger.info(f"设备 {device_type} 被识别为非杆塔，编号字段为{pole_number},不处理")
                    #    continue

            except:
                raise ValueError(f"模型返回的内容不是合法的 JSON: {result_text}")
                return False
            
        except Exception as e:
            logger.error(f"请求或解析失败: {e}")
            return False

    def handle(self, img_path: str, time_str) -> dict:
        result_list = []

        #YOLO裁剪
        count = gx_pn_yolo_manager._predict_pt(img_path)

        #
        if count <= 0:
            logger.warning(f"YOLO failed for image: {img_path}")
            return {
                    "success": True,
                    "result": []
            }
        
        for i in range(count):
            image_base_name = os.path.splitext(os.path.basename(img_path))[0]
            image_path = os.path.dirname(img_path)
            yolo_path = f"{image_path}/{image_base_name}_yolo_{i}.jpg"
            if not os.path.exists(yolo_path):
                logger.warning(f"yolo_path not found: {yolo_path}")
                continue

            if False == ocr_manager.run_ocr("PoleNumber", yolo_path, time_str, 1):
                continue
            
            #获取文本识别结果
            ocr_json_path = f"{image_path}/{image_base_name}_yolo_{i}_RegResult/{image_base_name}_yolo_{i}_result.json"
            self.get_text_from_ocr(ocr_json_path)

        #Qwen处理
        self.agent_process()

        return {
                "success": True,
                "result": self.result_text_list
        }

    def process(self, input_path: str) -> dict:
        result = {}

        #使用 time_ns() 并转换为毫秒
        timestamp_ms = time.time_ns() // 1_000_000
        time_str = str(timestamp_ms)
        
        result = self.handle(input_path, time_str)
        
        return result