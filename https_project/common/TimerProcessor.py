import logging
from datetime import datetime
logger = logging.getLogger("gpro7")

class TimerProcessor:
    def __init__(self):
        # 使用字典存储，这样可以同时启动多个不同的计时器
        self.start_times = {}
        logger.debug("TimerProcessor 初始化完成")

    def start(self, task_name):
        """记录开始时间"""
        now = datetime.now()
        # 存储毫秒级时间戳
        self.start_times[task_name] = now.timestamp() * 1000
        logger.debug(f"[{task_name}] 开始时间: {now.strftime('%H:%M:%S.%f')[:-3]}")

    def end(self, task_name):
        """记录结束时间并计算耗时"""
        if task_name not in self.start_times:
            logger.warning(f"计时器错误：尚未启动任务 [{task_name}]")
            return 0
            
        end_now = datetime.now()
        t2 = end_now.timestamp() * 1000
        t1 = self.start_times.pop(task_name) # 取出并删除，防止内存堆积
        
        duration_ms = int(t2 - t1)
        duration_sec = round(duration_ms / 1000, 3) # 转换为秒，保留三位小数
        
        logger.debug(f"[{task_name}] 结束时间: {end_now.strftime('%H:%M:%S.%f')[:-3]}")
        logger.debug(f"[{task_name}] 总耗时: {duration_ms} ms ({duration_sec} s)")
        
        return duration_ms
    
timer_manager = TimerProcessor()