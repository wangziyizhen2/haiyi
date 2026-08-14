import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from task import RuleTask

logger = logging.getLogger("pool")

class TaskPoolManager:
    def __init__(self, max_workers: int = 4):
        # 异步队列，用于存放由于并发高而堆积的任务
        self.queue = asyncio.Queue()
        # 线程池，匹配你的物理 CPU 核心数
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        self._is_running = False

    async def submit_task(self, task: RuleTask):
        """
        外部应用（如 server.py）调用此方法将任务丢进池子排队
        """
        await self.queue.put(task)
        logger.info(f"任务 {task.task_id} 已入队。当前队列堆积数: {self.queue.qsize()}")

    async def _consumer_loop(self):
        """
        后台守护协程：不断从队列中取出任务，交由线程池执行
        """
        self._is_running = True
        logger.info(f"全局任务池消费者已启动，最大并发工作线程: {self.thread_pool._max_workers}")
        
        while self._is_running:
            # 队列为空时会自动挂起等待，不占用 CPU
            task: RuleTask = await self.queue.get()
            try:
                loop = asyncio.get_running_loop()
                # 核心逻辑：将 task.execute (同步阻塞函数) 丢进线程池执行
                await loop.run_in_executor(self.thread_pool, task.execute)
            except Exception as e:
                logger.error(f"线程池调度任务 {task.task_id} 时发生系统异常: {e}")
            finally:
                # 标记该任务在队列中彻底处理完毕
                self.queue.task_done()

    def start_consumer(self):
        """暴露给主程序的启动入口"""
        return asyncio.create_task(self._consumer_loop())

    def shutdown(self):
        """优雅关闭任务池"""
        self._is_running = False
        self.thread_pool.shutdown(wait=True)
        logger.info("任务池已安全关闭")

# 暴露一个全局的单例任务池，供 server.py 导入使用
pool_manager = TaskPoolManager(max_workers=4)