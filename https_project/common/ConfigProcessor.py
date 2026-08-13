import os
import json
import logging
logger = logging.getLogger("gpro7")

CURRENT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_ROOT)

class ConfigProcessor:
    def __init__(self, project_root: str):
        self.project_root = project_root
        self.config_path = os.path.join(self.project_root, "configuration", "config.json")
        self.local_model = {}
        self.tianxuan = {}
        self._load_config()

    def _load_config(self):
        """加载并解析 JSON 配置文件"""
        if not os.path.exists(self.config_path):
            logger.warning(f"警告：未找到配置文件 {self.config_path}，将使用默认配置。")
            self.device = "cpu"
            self.concurrency_count = 1
            self.disk_usage_threshold_percent = 90
            self.cpu_count = 1
            return
            
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
            self.device = json_data.get("device", "cpu").lower()
            self.concurrency_count = json_data.get("concurrency_count", 1)
            self.concurrency_count = int(self.concurrency_count) if self.concurrency_count else 1
            self.disk_usage_threshold_percent = json_data.get("disk_usage_threshold_percent", 90)
            self.disk_usage_threshold_percent = int(self.disk_usage_threshold_percent) if self.disk_usage_threshold_percent else 90
            #self.vllm_url = json_data.get("vllm_url", "")
            #self.vllm_model_name = json_data.get("vllm_model_name", "")
            cpu_threads = os.cpu_count() or 1          #系统cpu数量
            self.cpu_threads = cpu_threads
            local_model = json_data.get("local_model", {})
            self.local_model["model_url"] = local_model.get("model_url", "")
            self.local_model["model_name"] = local_model.get("model_name", "")
            tianxuan = json_data.get("tianxuan", {})
            self.tianxuan["ip"] = tianxuan.get("ip", "")
            self.tianxuan["port"] = tianxuan.get("port", "")
            self.tianxuan["conversation_api"] = tianxuan.get("conversation_api", "")
            self.tianxuan["upload_file_api"] = tianxuan.get("upload_file_api", "")
            self.tianxuan["ak"] = tianxuan.get("ak", "")
            self.tianxuan["sk"] = tianxuan.get("sk", "")
            self.tianxuan["api_key"] = tianxuan.get("api_key", "")
            self.tianxuan["user_id"] = tianxuan.get("user_id", "")
            self.tianxuan["app_id"] = tianxuan.get("app_id", "")
            self.tianxuan["authorization"] = tianxuan.get("authorization", "")
            self.tianxuan["x_authorization"] = tianxuan.get("x_authorization", "")
            #logger.debug(f"配置加载成功: device={self.device}, concurrency_count={self.concurrency_count}, disk_usage_threshold_percent={self.disk_usage_threshold_percent}, vllm_url={self.vllm_url}, vllm_model_name={self.vllm_model_name}, cpu_count={self.cpu_count}")

        except Exception as e:
            logger.warning(f"读取 config.json 失败: {e}，将使用默认配置。")
            self.device = "cpu"
            self.concurrency_count = 1
            self.cpu_threads = 1
            self.disk_usage_threshold_percent = 90
            self.vllm_url = ""
            self.vllm_model_name = ""
            return
        
config_manager = ConfigProcessor(PROJECT_ROOT)