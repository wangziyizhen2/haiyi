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
class DupCheck(BaseTask):
    def __init__(self, sub_task_type):
        super().__init__()
        self.text_list = []
        self.agent_text_list = []
        self.dup_text_list = []
        self.sub_task_type = sub_task_type

    # ===============================
    # 写 result.json
    # ===============================
    def _save_result_json(self, img_root, result_obj):
        os.makedirs(img_root, exist_ok=True)
        out_path = os.path.join(img_root, "result.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, ensure_ascii=False, indent=2)

        logger.debug(f"Result saved to: {out_path}")
        
    def get_zip(self, time_str) -> int:
        #todo:调用api接口,目前暂不知道接口调用方式
        #假装调用会获取到zip文件
        #判断zip文件是否存在，解压到指定目录，获取解压后的图片路径列表
        #目前先假装有个图片路径
        
        url = "http://example.com/api/get_image"        
        output_path = os.path.join(PROJECT_ROOT, "results", "DupCheck", time_str)
        os.makedirs(output_path, exist_ok=True)

        #-------测试代码 start-------
        import shutil
        shutil.copy2(f'/data/gjs/project/gjs_https_project/1.zip', f'{output_path}')
        self.zip_path = os.path.join(PROJECT_ROOT, "results", "DupCheck", time_str, "1.zip")
        return 1
        #-------测试代码 end-------

        # 发送请求
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()  # 检查请求是否成功
        except requests.exceptions.Timeout as e:
            logger.error(f"请求图片失败: {e}")
            return 0
        except requests.exceptions.RequestException as e:
            logger.error(f"请求图片失败: {e}")
            return 0
        
        with open(output_path, "wb") as f:
            f.write(response.content)
            logger.debug(f"压缩包已保存到: {output_path}")
            self.zip_path = output_path

        return 1
    
    def unzip_file(self, time_str) -> int:
        #解压函数，解压到指定目录，获取解压后的图片路径列表
        unzip_path = os.path.join(PROJECT_ROOT, "results", "DupCheck", time_str, "unzip")
        self.unzip_path = unzip_path
        os.makedirs(unzip_path, exist_ok=True)
        try:
            with zipfile.ZipFile(self.zip_path, 'r', metadata_encoding='gbk') as zip_ref:
                zip_ref.extractall(unzip_path)
            return 1
        except Exception as e:
            logger.error(f"解压失败: {e}")
            return 0
        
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
        #从list中5个一组进行处理
        for i in range(0, len(self.text_list), 5):
            batch = self.text_list[i:i+5]
            formatted_batch = []
            for i, text_list in enumerate(batch):
                formatted_batch.append({
                    "id": f"item_{i}",
                    "text": text_list
                })
            #调用qwen2.5接口进行处理，得到结果后写入json
            if config_manager.local_model["model_url"] and config_manager.local_model["model_name"]:
                timer_manager.start("Transformer_VLLM")

            try:
                timeout = httpx.Timeout(120.0)

                client = OpenAI(
                    base_url=config_manager.local_model["model_url"],
                    api_key="EMPTY",
                    timeout=timeout
                )

                if self.sub_task_type == "PoleNameplate" or self.sub_task_type == "Switch":
                    system_content = AgentPrompt.PoleContent
                
                response = client.chat.completions.create(
                    model=config_manager.vllm_model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": system_content
                        },
                        {
                            "role": "user",
                            "content": f"请处理以下这批实际任务数据：\n{formatted_batch}"
                        }
                    ],
                    max_tokens=2048,
                    response_format={ "type": "json_object" }, # 强制输出合法 JSON
                    temperature=0.0                            # 提取任务必须用 0.0，拒绝任何随机发散
                )
                    
                # 4. 解析结果
                result_text = response.choices[0].message.content
                try:
                    structured_data = json.loads(result_text) # 验证是否为合法 JSON
                    structured_results = structured_data.get("results", [])
                    #格式为
                    '''
                    {
                        'id': 'item_0',
                        'line_name': '10kV 镇恒线',
                        'is_pole': True,
                        'device_type': '杆塔',
                        'pole_number': '1号'
                    }
                    '''
                    #遍历json数组
                    for item in structured_results:
                        item_id = item.get("id", "")
                        line_name = item.get("line_name", "")
                        is_pole = item.get("is_pole", False)
                        category = item.get("category", "")
                        pole_number = item.get("pole_number", "")
                        equipment_name = item.get("equipment_name", "")

                        if self.sub_task_type == "PoleNameplate":
                            #杆塔编号的判断
                            if is_pole == True and category == "pole":
                                self.agent_text_list.append(f"{pole_number.replace(' ', '')}")
                        elif self.sub_task_type == "Switch":
                            #开关、刀闸等的判断
                            if is_pole == False and category == "equipment":
                                self.agent_text_list.append(f"{equipment_name.replace(' ', '')}")
                        #if is_pole == False:
                        #    logger.info(f"设备 {device_type} 被识别为非杆塔，编号字段为{pole_number},不处理")
                        #    continue

                except:
                    raise ValueError(f"模型返回的内容不是合法的 JSON: {result_text}")
                
            except Exception as e:
                logger.error(f"❌ 请求或解析失败: {e}")

    def get_final_result(self):
        counter = Counter(self.agent_text_list)
        self.dup_text_list = [item for item,count in counter.items() if count > 1]
  
    def handle(self, time_str) -> dict:
        result_list = []
        extensions = ['*.jpg', '*.jpeg', '*.png']
        from pathlib import Path
        unzip_path = Path(self.unzip_path)
        files = []
        for ext in extensions:
            files.extend(unzip_path.rglob(ext))

        for file in files:
            #如果是变压器铭牌等，不需要yolo、paddleocr识别
            #YOLO裁剪
            count = gx_pn_yolo_manager._predict_pt(str(file))
            #PaddleOCR识别
            if count <= 0:
                logger.warning(f"YOLO failed for image: {file}")
                continue
            for i in range(count):
                image_base_name = os.path.splitext(os.path.basename(file))[0]
                image_path = os.path.dirname(file)
                yolo_path = f"{image_path}/{image_base_name}_yolo_{i}.jpg"
                if not os.path.exists(yolo_path):
                    logger.warning(f"yolo_path not found: {yolo_path}")
                    continue

                if False == ocr_manager.run_ocr("DupCheck", yolo_path, time_str, 1):
                    continue
                
                #获取文本识别结果
                ocr_json_path = f"{image_path}/{image_base_name}_yolo_{i}_RegResult/{image_base_name}_yolo_{i}_result.json"
                self.get_text_from_ocr(ocr_json_path)

            #Qwen2.5处理
        self.agent_process()
        self.get_final_result()

        return {
                    "success": True,
                    "result": self.dup_text_list
            }

    def process(self) -> dict:
        result = {}
        #使用 time_ns() 并转换为毫秒
        timestamp_ms = time.time_ns() // 1_000_000
        time_str = str(timestamp_ms)

        SUB_TASK_TYPE_LIST = ["PoleNameplate", "Switch"]
        if self.sub_task_type == "" or self.sub_task_type == None or self.sub_task_type not in SUB_TASK_TYPE_LIST:
            return {
                    "success": False,
                    "result": [],
                    "error_message": "invalid sub_task_type"
            }

        #获取压缩包
        if self.get_zip(time_str) == 0:
            return {
                    "success": False,
                    "result": [],
                    "error_message": "Failed to get zip file"
            }

        #解压,获取图片路径
        if self.unzip_file(time_str) == 0:
            return {
                    "success": False,
                    "image": "",
                    "result": [],
                    "error_message": "Failed to unzip file"
            }
        
        result = self.handle(time_str)
        
        return result