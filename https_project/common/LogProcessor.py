# common/bootstrap.py
import os
import logging


# common/bootstrap.py
import logging

def setup_log_env(project_root):
    # ... (前面的路径配置不变) ...
    log_dir = os.path.join(project_root, "log")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "ocr.log")
    
    # 1. 创建一个专属的 Logger，名字叫 
    app_logger = logging.getLogger("gpro7")
    app_logger.setLevel(logging.DEBUG) # 明确设置为 DEBUG
    app_logger.propagate = False # 关闭冒泡，防止被 root 的错误配置干扰
    
    # 2. 手动创建处理器并添加到 app_logger，而不是添加到 root
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s"))
    app_logger.addHandler(fh)
    
    # 3. 如果需要控制台，也加到 app_logger
    #sh = logging.StreamHandler()
    #app_logger.addHandler(sh)
    
    return app_logger # 返回这个 Logger