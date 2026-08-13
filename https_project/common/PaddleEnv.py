import os
import logging
logger = logging.getLogger("gpro7")

def setup_paddle_device(config_manager):
    """根据配置决定是否注入 CPU 环境变量"""
    # 全局屏蔽烦人的外网连通性检查警告
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

    if config_manager.device == "cpu":
        logger.info("====== ConfigProcessor: 当前为 CPU 模式，已注入底层环境变量 ======")
        os.environ["FLAGS_enable_pir_api"] = "0"
        os.environ["FLAGS_use_mkldnn"] = "0"
        os.environ["FLAGS_cudnn_deterministic"] = "1"
    else:
        logger.info(f"ConfigProcessor: 当前为 {config_manager.device.upper()} 模式，跳过环境变量注入")