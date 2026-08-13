import os
import logging
import json
import time
import requests
from datetime import datetime
import numpy as np
import zipfile
from services.BaseTask.BaseTask import BaseTask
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
class DupPoleNameplateSN(BaseTask):
    def __init__(self):
        super().__init__()
        self.text_list = []
        self.agent_text_list = []
        self.dup_text_list = []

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
        output_path = os.path.join(PROJECT_ROOT, "results", "DupPoleNameplateSN", time_str)
        os.makedirs(output_path, exist_ok=True)

        #-------测试代码 start-------
        import shutil
        shutil.copy2(f'/data/gjs/project/gjs_https_project/1.zip', f'{output_path}')
        self.zip_path = os.path.join(PROJECT_ROOT, "results", "DupPoleNameplateSN", time_str, "1.zip")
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
        unzip_path = os.path.join(PROJECT_ROOT, "results", "DupPoleNameplateSN", time_str, "unzip")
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
        print(f"gjs test --> rec_texts is {rec_texts}")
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

                print(f"gjs test --> formatted_batch is {formatted_batch}")

                client = OpenAI(
                    base_url=config_manager.local_model["model_url"],
                    api_key="EMPTY",
                    timeout=timeout
                )

                system_content = """你是一个严谨的无情的数据提取机器。
                        用户会传入一个包含多个任务的 JSON 数组，每个任务包含一个 `id` 和一个 `text` 列表。
                        请严格为每一个任务提取信息，并返回一个包含 `results` 数组的 JSON 对象。

                        【最高优先级铁律（防偷懒与防崩溃）】
                        1. 一一对应：输入包含多少个元素，你的 `results` 数组就必须严格包含多少个结果！绝不允许遗漏。
                        2. 绝对白名单过滤（抗噪音）：输入的 text 中会包含大量 OCR 误识别的杂字（如随机的英文字母组合 AC/AV/XYZ、厂家名字、警告标语、乱码等）。你必须开启“白名单视线”，**只寻找**电压等级、线路名、设备类型和编号。对所有不认识的杂字，必须在心里直接将它们彻底删除、无视，绝对不要让它们影响你的判断！

                        【提取与字段规则】
                        1. 字段拼接：若包含分支名称（如“某某支”）和号数（如“1号”），必须无缝拼接成完整的编号。
                        2. 设备排他：若文本中包含“开关”、“刀闸”、“熔断器”，说明这是设备不是杆塔。必须将 `is_pole` 设为 false，`pole_number` 设为 null，提取具体的 `device_type`。
                        3. 差异化补全：
                        - 允许把 "V" 补全为 "10kV"，"专" 补全为 "专线"，作为 `line_name`。
                        - 绝对禁止臆想补全 `pole_number`，找不到数字就是 null。

                        【期望的 JSON 格式化骨架】
                        {
                        "results": [
                            {
                            "id": "必须与输入数据的id对应",
                            "line_name": "杆塔/线路名称",
                            "is_pole": true/false,
                            "device_type": "设备类型(杆塔/开关/刀闸等)",
                            "pole_number": "完整的杆塔编号或null"
                            }
                        ]
                        }

                        【Few-Shot 学习示例】
                        输入：
                        [
                            {"id": "item_0", "text": ["10kv", "专线", "中建七局金仑路1号基建变支", "1号"]},
                            {"id": "item_1", "text": ["10kv", "专线", "开关", "05"]},
                            {"id": "item_2", "text": ["任意杂字公司", "XYZ字母", "V", "镇恒", "12号", "AC", "危险标记"]}
                        ]
                        输出：
                        {
                        "results": [
                            {"id": "item_0", "line_name": "10kV专线", "is_pole": true, "device_type": "杆塔", "pole_number": "中建七局金仑路1号基建变支1号"},
                            {"id": "item_1", "line_name": "10kV专线", "is_pole": false, "device_type": "开关", "pole_number": null},
                            {"id": "item_2", "line_name": "10kV镇恒线", "is_pole": true, "device_type": "杆塔", "pole_number": "12号"}
                        ]
                        }
                        """
                
                response = client.chat.completions.create(
                    model=config_manager.local_model["model_name"],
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
                print(f"gjs test --> result_text is {result_text}")
                try:
                    structured_data = json.loads(result_text) # 验证是否为合法 JSON
                    print(f"gjs test --> structured_data is {structured_data}")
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
                        is_pole = item.get("is_pole", True)
                        device_type = item.get("device_type", "")
                        pole_number = item.get("pole_number", "")

                        if is_pole == False:
                            logger.info(f"设备 {device_type} 被识别为非杆塔，编号字段为{pole_number},不处理")
                            continue

                        self.agent_text_list.append(f"{device_type.replace(' ', '')}{pole_number.replace(' ', '')}")

                        '''
                        self.agent_text_list.append({
                            "id": item_id,
                            "line_name": line_name.replace(" ", ""),
                            "is_pole": is_pole,
                            "sn": f"{device_type.replace(' ', '')}{pole_number.replace(' ', '')}"
                            #"device_type": device_type.replace(" ", ""),
                            #"pole_number": pole_number.replace(" ", "")
                        })
                        '''

                except:
                    raise ValueError(f"模型返回的内容不是合法的 JSON: {result_text}")
                
            except Exception as e:
                print(f"❌ 请求或解析失败: {e}")

    def get_final_result(self):
        counter = Counter(self.agent_text_list)
        self.dup_text_list = [item for item,count in counter.items() if count > 1]
        print(f"gjs test --> dup_text_list is {self.dup_text_list}")
        
    def handle(self, time_str) -> dict:
        result_list = []
        extensions = ['*.jpg', '*.jpeg', '*.png']
        from pathlib import Path
        unzip_path = Path(self.unzip_path)
        files = []
        for ext in extensions:
            files.extend(unzip_path.rglob(ext))

        for file in files:
            print(file)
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

                if False == ocr_manager.run_ocr("DupPoleNameplateSN", yolo_path, time_str, 1):
                    continue
                
                #获取文本识别结果
                ocr_json_path = f"{image_path}/{image_base_name}_yolo_{i}_RegResult/{image_base_name}_yolo_{i}_result.json"
                self.get_text_from_ocr(ocr_json_path)

                #result_list.append(ocr_result)
            #Qwen2.5处理
        print(f"gjs test --> text_list is {self.text_list}")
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