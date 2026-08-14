import logging
from sqlalchemy import create_engine
import pymysql
from pymysql.cursors import DictCursor

logger = logging.getLogger("db")

class MySQLManager:
    def __init__(self):
        self.engine = None

    def init_db(self, db_url: str, pool_size: int = 4):
        """
        初始化数据库连接池
        db_url 依然是 mysql+pymysql://用户名:密码@主机地址:端口/数据库名
        """
        self.engine = create_engine(
            db_url,
            pool_size=pool_size,
            max_overflow=2,
            pool_recycle=3600,
            pool_pre_ping=True
        )
        logger.info("MySQL 全局连接池初始化成功。")

    def close(self):
        if self.engine:
            self.engine.dispose()
            logger.info("MySQL 全局连接池已关闭。")

    def fetch_one(self, sql: str, params: tuple = None):
        """查询单条记录，支持 %s 原生占位符"""
        #raw_connection() 会绕过 SQLAlchemy 的解析，直接底层的 PyMySQL 连接
        with self.engine.raw_connection() as conn:
            #使用 DictCursor 确保返回的是字典而不是纯元组
            with conn.cursor(cursor=DictCursor) as cursor:
                cursor.execute(sql, params or ())
                return cursor.fetchone()

    def fetch_all(self, sql: str, params: tuple = None):
        """查询多条记录，返回字典列表"""
        with self.engine.raw_connection() as conn:
            with conn.cursor(cursor=DictCursor) as cursor:
                cursor.execute(sql, params or ())
                return cursor.fetchall()

    def execute(self, sql: str, params: tuple = None):
        """执行增删改，支持 %s"""
        with self.engine.raw_connection() as conn:
            with conn.cursor() as cursor:
                try:
                    cursor.execute(sql, params or ())
                    conn.commit()  # 底层连接需要手动提交事务
                    return cursor.rowcount
                except Exception as e:
                    conn.rollback()  # 发生异常自动回滚
                    raise e

# 暴露全局单例对象
db_manager = MySQLManager()
ocsdb_manager = MySQLManager()