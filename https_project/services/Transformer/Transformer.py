import os
import logging
import json
import time
from datetime import datetime
import math
import numpy as np
from openai import OpenAI
from openai import APITimeoutError, APIConnectionError
import base64
from PIL import Image
import io
import httpx
from services.BaseTask.BaseTask import BaseTask
from common.OCRProcessor import ocr_manager
#from common.YellowRegionProcessor import yellow_manager
from common.TimerProcessor import timer_manager
from common.ConfigProcessor import config_manager

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")

logger = logging.getLogger("gpro7")

class Transformer(BaseTask):
    def _save_result_json(self, img_root, result_obj):
        os.makedirs(img_root, exist_ok=True)
        out_path = os.path.join(img_root, "result.json")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, ensure_ascii=False, indent=2)

        logger.debug(f"Result saved to: {out_path}")

    def is_valid_json(self, string):
        """检查字符串是否是合法的 JSON"""
        try:
            json.loads(string)
            return True
        except (json.JSONDecodeError, TypeError):
            return False

    def encode_and_resize_image(self, image_path, max_size):
        """等比例压缩图片，极大提升大模型推理速度"""
        with Image.open(image_path) as img:
            # 将图片转化为 RGB 模式（防止 RGBA 报错）
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 计算缩放比例，保持长宽比
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # 将压缩后的图片保存到内存中，并转为 base64
            buffer = io.BytesIO()
            # 压缩质量设为 85，进一步减小传输体积
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def handle(self, img_path: str, time_str) -> dict:
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        '''
        #创建上传文件的session
        if self.tx_new_session() is False:
            logger.error("创建文件上传会话失败，无法继续后续操作")
            return {
                "success": False,
                "error_message": "Failed to create session"
            }
        
        #上传文件
        if self.tx_file_upload(img_path) is False:
            logger.error("文件上传失败，无法继续后续操作")
            return {
                "success": False,
                "error_message": "Failed to upload file"
            }
        
        #提示词已经在Agent中写好
        query = f"描述图片中的内容"
        if self.tx_conversation(query) is False:
            logger.error("对话处理失败，无法继续后续操作")
            return {
                "success": False,
                "error_message": "Failed to process agent conversation"
            }
        else:
            #得到json结果
            self.tx_result_json
            return {
                "success": True,
                "result": self.tx_result_json
            }
        '''

        #调用vl模型识别
        if config_manager.local_model["model_url"] and config_manager.local_model["model_name"]:
            timer_manager.start("Transformer_VLLM")

            try:
                # 使用压缩函数读取图片
                max_size = 1024
                base64_image = self.encode_and_resize_image(img_path, max_size)

                # 配置超时
                timeout = httpx.Timeout(120.0)

                client = OpenAI(
                    base_url=config_manager.local_model["model_url"],
                    api_key="EMPTY",
                    timeout=timeout
                )

                response = client.chat.completions.create(
                model=config_manager.local_model["model_name"],
                messages=[
            {
                "role": "system",
                "content": """你是一个纯粹的、无意识的 JSON 格式化工具。
        你的输出必须且只能包含两个顶层键（Root Keys）："parameters" 和 "tables"。
        绝对禁止生成 "image_understanding"、"extraction_result"、"analysis" 等任何带有解释或推理性质的顶层键。"""
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": """请提取图片中的设备信息，并严格填入以下 JSON 骨架中。

                【唯一合法输出骨架】
                {
                    "parameters": {
                    // 仅在此处动态填入图片上的键值对
                    },
                    "tables": [
                    ]
                }

                【强制提取规则】
                1. 强制中文键名（原词摘录）：图片上印的中文标签叫什么，JSON 的键名就原封不动填什么。绝对禁止擅自将键名翻译成英文（例如禁止输出 rated_voltage，必须输出 "额定电压"）！
                2. 强制拼接单位：铭牌参数通常分为三列排版（参数名、数值、单位）。如果数值和单位在视觉上是分开的（如数字 12，最右侧是 kV），必须将它们无缝拼接作为最终的值输出（例如 "12kV"）。绝对不能丢弃单位。
                3. 严格区分“网格”与“表格”：即使图片上的参数被画在了方框或网格线里，只要它们本质上是“标签-值”的关系，就必须全部放入 parameters 中。tables 数组仅用于真正的多行列表数据（例如变压器的多个分接位置参数）。如果不包含真正的列表数据，tables 必须保持为空数组 []！"""
                    }
                ]
            }
        ],
                    max_tokens=2048,
                    response_format={ "type": "json_object" },
                    # 【可选加固】：稍微降低 temperature 可以减少大模型“发散/创造”的概率，让它更死板
                    temperature=0.1
                )

                timer_manager.end("Transformer_VLLM")
                #检查是否为json格式 todo
                content = response.choices[0].message.content
                if self.is_valid_json(content):
                    data = json.loads(content)
                    return{
                    "success": True,
                    "result": data}
                else:
                    return {
                    "success": False,
                    "error_message": f"content is not a valid json: {content}"
                }


            except APITimeoutError as e:
                timer_manager.end("Transformer_VLLM")
                logger.warning(f"VLLM 推理超时: {e}")
                #处理超时情况，比如返回默认值或重试
                
            except APIConnectionError as e:
                timer_manager.end("Transformer_VLLM")
                logger.error(f"无法连接到 VLLM 服务: {e}")
                
            except Exception as e:
                timer_manager.end("Transformer_VLLM")
                logger.error(f"其他错误: {e}")
        else:
            logger.warning("VLLM model URL not configured, skipping VLLM inference.")
            return {
                    "success": False,
                    "error_message": f"no VLLM model."
                }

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
            "Transformer",
            time_str
        )
        self.register_del_path(del_root)
        
        return result