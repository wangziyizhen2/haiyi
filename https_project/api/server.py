import os
from common.LogProcessor import setup_log_env
setup_log_env(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # 初始化日志环境

import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form, Body
from api.manager import Manager

logger = logging.getLogger("gpro7")
starttime = datetime.now()
logger.debug(f"主程序开始启动,启动时间: {starttime.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
app = FastAPI(title="OCR Service", version="2.1")
@app.post("/")
async def ocr_entry(
        request: Request,
        file: UploadFile | None = File(None),
        task_type: str | None = Form(None),
        sub_task_type: str | None = Form(None),
        feeder: str | None = Form(None),
):
    manager = Manager()

    try:
        #准备数据
        await manager.parse_and_prepare_files(request, file, task_type, sub_task_type, feeder)
        #推理
        results = await manager.execute_task()
        return results

    except Exception as e:
        logger.error(f"请求处理发生未捕获异常: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        #把相关的 request 目录和 result 目录删干净
        manager.cleanup_all()