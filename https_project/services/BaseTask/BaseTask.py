import os
import shutil
import requests
from requests.exceptions import RequestException, Timeout, ConnectionError
import requests.auth
import logging
from common.ConfigProcessor import config_manager
import subprocess

import uuid
import time
import json
import hashlib
import datetime
import hmac

from urllib.parse import urlencode, urlparse

logger = logging.getLogger("gpro7")

class BMLServiceAuth(requests.auth.AuthBase):
    """service http auth"""
    def __init__(self):
        self.ak = config_manager.tianxuan["ak"]
        self.sk = config_manager.tianxuan["sk"]
        self.user_id = config_manager.tianxuan["user_id"]

    def __call__(self, r):
        r.headers["X-Bce-Request-ID"] = uuid.uuid4().hex
        r.headers["Sign-Time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()))
        r.headers["Access-Key"] = self.ak

        # set token
        encode_str = '' if 'application/json' not in r.headers.get('Content-Type', '') or not r.body else r.body
        if isinstance(encode_str, bytes):
            encode_str = str(encode_str, encoding='utf-8')

        encode_str = encode_str + self.sk + r.headers["X-Bce-Request-ID"] + r.headers["Sign-Time"]
        sha256 = hashlib.sha256(bytes(encode_str, encoding='utf-8'))
        r.headers["Token"] = sha256.hexdigest()

        return r


class BaseTask:
    def __init__(self, sub_task_type=""):
        self.ip = config_manager.tianxuan.get("ip") or ""
        self.port = config_manager.tianxuan.get("port") or ""
        self.app_id = config_manager.tianxuan.get("app_id") or ""
        self.authorization = config_manager.tianxuan.get("authorization") or ""
        self.x_authorization = config_manager.tianxuan.get("x_authorization") or ""
        self.new_session_api = config_manager.tianxuan.get("new_session_api") or ""
        self.file_upload_api = config_manager.tianxuan.get("file_upload_api") or ""
        self.conversation_api = config_manager.tianxuan.get("conversation_api") or ""

        self.new_session_url = f"http://{self.ip}:{self.port}{self.new_session_api}"
        self.file_upload_url = f"http://{self.ip}:{self.port}{self.file_upload_api}"
        self.conversation_url = f"http://{self.ip}:{self.port}{self.conversation_api}"
        
        self.request_id = ""
        self.conversation_id = ""
        self.file_id = ""

        self.tx_result_json = ""
        # 已生成/待删除 文件目录
        self.generated_paths = []

    def register_del_path(self, path: str):
        """子类在生成路径后，调用此方法登记"""
        self.generated_paths.append(path)

    def process(self):
        """业务逻辑入口，由外界调用"""
        raise NotImplementedError("Subclasses must implement process()")

    #重载process方法，支持传入图片路径
    def process(self, img_path: str):
        """业务逻辑，由子类实现"""
        raise NotImplementedError("Subclasses must implement process()")

    def cleanup(self):
        """统一的清理方法 外界只需调用"""
        if not self.generated_paths:
            return

        for path in self.generated_paths:
            if os.path.exists(path):
                try:
                    # 如果是目录用 rmtree，如果是文件用 remove
                    if os.path.isdir(path):
                        shutil.rmtree(path, ignore_errors=True)
                    else:
                        os.remove(path)
                    logger.debug(f"已清理任务路径: {path}")
                except Exception as e:
                    logger.error(f"清理路径失败 {path}: {e}")

    #创建新会话
    def tx_new_session(self):
        payload = json.dumps({"app_id": self.app_id})
        #-L跟随重定向，-X POST
        cmd = [
            "curl", "-s", "-L", "-X", "POST", self.new_session_url,
            "-H", f"Authorization: {self.authorization}",
            "-H", "Content-Type: application/json",
            "-d", payload
        ]

        try:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=True, timeout=10)
            logger.info(f"new session start and curl cmd is {cmd}")
            
            data = json.loads(result.stdout)
            self.request_id = data.get("request_id", "")
            self.conversation_id = data.get("conversation_id", "")
            return True

        except subprocess.CalledProcessError as e:
            logger.error(f"new session failed with exit code {e.returncode}, stderr: {e.stderr}")
        except Exception as e:
            logger.error(f"new session error: {e}")
        return False
    
    #文件上传
    def tx_file_upload(self, file_path):
        if self.app_id == "" or self.conversation_id == "":
            logger.error(f"app_id is null or conversation_id is null...")
            return False
        
        payload = {
            "app_id": self.app_id,
            "conversation_id": self.conversation_id
        }

        ext = os.path.splitext(file_path)[1].lower()
        mime_map = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.bmp': 'image/bmp',
        }

        if ext not in mime_map:
            logger.warning(f"错误: 不支持的图片格式 {ext}，仅支持 png、jpg、jpeg、bmp")
            return False
        
        mime_type = mime_map[ext]
        filename = os.path.basename(file_path)
        #files = [('file', (filename, open(file_path, 'rb'), mime_type))]

        headers = {
            "User-Agent": "iAPI/1.0.0 (http://iapi.baidu-int.com)",
            'X-Authorization':self.x_authorization
            }
        try:
            with open(file_path, 'rb') as f:
                files = [('file', (filename, f, mime_type))]
                response = requests.request("POST", self.file_upload_url, headers=headers, data=payload, files=files, timeout=30)
                res_data = response.json()
                self.file_id = res_data.get("id", "")
                return True
        except Exception as e:
            logger.error(f"file upload error: {e}")
            return False

        return False
    
    def tx_conversation(self, query):
        payload_dict = {
            "app_id": self.app_id,
            "query": query,
            "stream": True,
            "conversation_id": self.conversation_id,
            "file_ids": [self.file_id] if self.file_id else [] 
        }
        payload = json.dumps(payload_dict)

        cmd = [
            "curl", "-s", "-N", "-L", "-X", "POST", self.conversation_url,
            "-H", f"Authorization: {self.authorization}",
            "-H", "Content-Type: application/json",
            "-d", payload
        ]

        try:
            logger.debug(f"start conversation and cmd is {cmd}...")
            
            #result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=True, timeout=60)
            logger.debug(f"result is {result.stdout}")
            stdout_str = result.stdout
            for line in stdout_str.splitlines():
                line = line.strip()

                #忽略空行 和 不是以data:开头的行
                if not line or not line.startswith("data:"):
                    continue

                #去掉开头的data: 拿到json
                json_string = line[5:] if line.startswith("data:") else line

                try:
                    data_dict = json.loads(json_string)
                    if "outputs" in data_dict:
                        outputs = data_dict["outputs"]
                        code_str = outputs.get("code", "") #里面全是斜杠
                        code_dict = json.loads(code_str)
                        result_json = code_dict.get("result", "")
                        if "```json" in result_json:
                            json_str = result_json.split("```json")[1].split("```")[0].strip()
                            final_data = json.loads(json_str)
                            logger.debug(f"final_data is {final_data}")
                            self.tx_result_json = final_data
                        #类似 
                except json.JSONDecodeError as e:
                    logger.error(f"conversation json error:{e}")
            
            return True
        except Exception as e:
            logger.error(f"conversation error: {e}")
            return False