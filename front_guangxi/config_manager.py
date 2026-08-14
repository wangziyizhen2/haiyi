"""
config_manager.py
INI 配置文件管理类 - 自动解析，直接暴露属性
"""

import os
import configparser


class ConfigManager:
    """INI 配置文件管理类"""
    
    def __init__(self, config_path=None):
        """
        初始化配置管理器，自动解析配置文件
        
        Args:
            config_path: 配置文件路径
        """
        # 配置属性（先初始化为空）
        self.host = "0.0.0.0"
        self.port = 7776

        self.db_host = ""
        self.db_port = 3306
        self.db_user = ""
        self.db_password = ""
        self.db_name = ""
        
        self.ocsdb_host = ""
        self.ocsdb_port = 3306
        self.ocsdb_user = ""
        self.ocsdb_password = ""
        self.ocsdb_name = ""
        
        self.ocr_ip = ""
        self.ocr_port = 7711
        self.ocr_timeout = 240
        
        self.web_ip = ""
        self.web_port = 33621
        
        # 如果传入了配置文件路径，自动加载
        if config_path and os.path.exists(config_path):
            self._load(config_path)
    
    def _load(self, config_path):
        """加载并解析配置文件"""
        config = configparser.ConfigParser()
        config.optionxform = str
        config.read(config_path, encoding='utf-8')

        #server
        self.host = self._get(config, "server", "host", "")
        self.port = self._get_int(config, "server", "port", 7776)
        
        #db
        self.db_host = self._get(config, "db", "host", "")
        self.db_port = self._get_int(config, "db", "port", 3306)
        self.db_user = self._get(config, "db", "user", "")
        self.db_password = self._get(config, "db", "password", "")
        self.db_name = self._get(config, "db", "database", "")
        
        #ocsdb
        self.ocsdb_host = self._get(config, "ocsdb", "host", "")
        self.ocsdb_port = self._get_int(config, "ocsdb", "port", 3306)
        self.ocsdb_user = self._get(config, "ocsdb", "user", "")
        self.ocsdb_password = self._get(config, "ocsdb", "password", "")
        self.ocsdb_name = self._get(config, "ocsdb", "database", "")
        
        #ocrserver
        self.ocr_ip = self._get(config, "ocrserver", "ip", "")
        self.ocr_port = self._get_int(config, "ocrserver", "port", 7711)
        self.ocr_timeout = self._get_int(config, "ocrserver", "timeout", 240)
        
        #webserver
        self.web_ip = self._get(config, "webserver", "ip", "")
        self.web_port = self._get_int(config, "webserver", "port", 33621)
    
    def _get(self, config, section, key, default=""):
        """获取字符串配置"""
        try:
            return config.get(section, key)
        except:
            return default
    
    def _get_int(self, config, section, key, default=0):
        """获取整数配置"""
        try:
            return config.getint(section, key)
        except:
            return default


# ========== 创建全局实例 ==========

config_manager = ConfigManager("config.ini")