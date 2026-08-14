import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, status
import uvicorn
import os
from task import RuleTask
from pool_manager import pool_manager
from db_manager import db_manager
from db_manager import ocsdb_manager
from urllib.parse import quote_plus
from config_manager import config_manager

log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.log")
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    filename=log_file_path,  #指定日志输出的文件名
    filemode="a",            #"a" 追加写入 (Append)，"w" 每次启动覆盖 (Write)
    encoding="utf-8"         #确保中文日志不会乱码
)

logger = logging.getLogger("server")

@asynccontextmanager
async def lifespan(app: FastAPI):
    #FastAPI 启动时：开启任务池的消费者去后台干活
    consumer_task = pool_manager.start_consumer()
    #自动对密码进行 URL 安全编码 (会将 @ 自动变成 %40)
    safe_pwd = quote_plus(config_manager.db_password)
    #动态拼接出安全的 DB_URL
    DB_URL = f"mysql+pymysql://{config_manager.db_user}:{safe_pwd}@{config_manager.db_host}:{config_manager.db_port}/{config_manager.db_name}"
    db_manager.init_db(DB_URL, pool_size=4)

    #初始化ocs系统的db
    ocssafe_pwd = quote_plus(config_manager.ocsdb_password)
    OCSDB_URL = f"mysql+pymysql://{config_manager.ocsdb_user}:{ocssafe_pwd}@{config_manager.ocsdb_host}:{config_manager.ocsdb_port}/{config_manager.ocsdb_name}"
    ocsdb_manager.init_db(OCSDB_URL, pool_size=4)

    yield
    #FastAPI 关闭时：停止接收新任务并安全关闭线程池
    pool_manager.shutdown()
    consumer_task.cancel()
    db_manager.close()
    ocsdb_manager.close()

#禁用默认文档，保持纯 HTTP 接口
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.post("/api/v1/receive")
async def receive_request(request: Request):
    """
    接收 HTTP POST 请求，只处理 application/json
    """

    #Header 拦截
    if "application/json" not in request.headers.get("Content-Type", "").lower():
        raise HTTPException(status_code=415, detail="Only application/json is supported.")
    
    #解析 JSON
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    #业务预处理与 Task 生成
    #JSON 中包含一个规则列表，遍历它并生成多个任务对象
    dwbm = payload.get("dwbm", "")
    start_time = payload.get("start_time", "")
    end_time = payload.get("end_time", "")
    if dwbm == "" or start_time == "" or end_time == "":
        raise HTTPException(status_code=400, detail="Missing required fields: dwbm, start_time, or end_time.")
    rules = payload.get("rules", [])
    #if not rules:
        # 兼容单条规则的情况
    #    rules = [payload]
        
    created_tasks = []
    for rule_data in rules:
        #将 JSON 数据实例化为 task.py 中的 RuleTask 对象
        tmjhGzmc = rule_data.get("tmjhGzmc", "")
        if tmjhGzmc == "":
            logger.warning("payload rule data no tmjhGzmc, skip this rule")
            continue

        rule_data.update({
            "dwbm":dwbm,
            "start_time":start_time,
            "end_time":end_time,
            "ryid":""
        })
        new_task = RuleTask(rule_data)
        #将生成的任务对象丢进任务池排队
        await pool_manager.submit_task(new_task)
        created_tasks.append(new_task.task_id)

    #立刻返回，不阻塞
    return {
        "code": 0,
        "msg": f"Successfully created and queued {len(created_tasks)} tasks",
        "data": ""
    }


if __name__ == "__main__":
    # 启动 HTTP 应用
    uvicorn.run(app, host=config_manager.host, port=config_manager.port)