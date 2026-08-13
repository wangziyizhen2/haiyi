import os
import uuid
import shutil
import zipfile
import logging
import asyncio
from fastapi import HTTPException, Request, UploadFile

from common.OCRProcessor import ocr_manager,nameplate_ocr_manager
from common.YellowRegionProcessor import yellow_manager
from common.TimerProcessor import timer_manager
from common.ConfigProcessor import config_manager

from services.DeviceName.DeviceName import DeviceName
from services.Temperature.Temperature import Temperature
from services.PressureGaugeNeedle.PressureGaugeNeedle import PressureGaugeNeedle
from services.Nameplate.Nameplate import Nameplate
from services.PoleSwitch.PoleSwitch import PoleSwitch
from services.Transformer.Transformer import Transformer
from services.DupCheck.DupCheck import DupCheck
from services.PoleDeviceSN.PoleDeviceSN import PoleDeviceSN
from services.Cross.Cross import Cross
from services.LeaveBlank.LeaveBlank import LeaveBlank
from pydantic import BaseModel
# ... 导入其他任务类 ...

CURRENT_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_ROOT)

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
IMG_TASK_TYPES = {"DeviceName", "Temperature", "PressureGaugeNeedle", "变压器", "杆塔编号", "开关编号", "Nameplate", "PoleSwitch", "Transformer", "DupCheck"}
SVG_TASK_TYPES = {"no_cross", "self_cross", "too_many_cross", "leave_blank"}
TASK_TYPE_MAP = {
    "变压器":"Transformer"
}

logger = logging.getLogger("gpro7")

class Manager:
    def __init__(self):
        self.request_id = None
        self.request_dir = None
        self.final_images_path = []
        self.task_instance = None  # 绑定的具体业务对象 (如 DeviceNameTask)
        self.sub_task_type = ""

    #检查磁盘使用率
    def is_disk_full(self, path: str, threshold_percent) -> bool:
        """检查指定路径所在磁盘的使用率是否超过阈值"""
        total, used, free = shutil.disk_usage(path)
        usage_rate = used / total
        return usage_rate > (threshold_percent/100)
    
    # 递归收集图片
    def collect_images(self, base_dir: str):
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        images = []
        for root, _, files in os.walk(base_dir):
            for f in files:
                if f.lower().endswith(exts):
                    images.append(os.path.join(root, f))
        return images

    #压缩包解压
    def safe_extract_zip(self, zip_path: str, extract_to: str):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                name = info.filename

                # === 处理 Windows 中文 zip 文件名 ===
                try:
                    # CP437 → GBK（Windows 默认）
                    name = name.encode("cp437").decode("gbk")
                except Exception:
                    # 如果失败，保持原样（兼容 UTF-8 zip）
                    pass

                # 防止 Zip Slip
                target_path = os.path.abspath(os.path.join(extract_to, name))
                if not target_path.startswith(os.path.abspath(extract_to)):
                    raise HTTPException(status_code=400, detail="Illegal zip content")

                # 创建目录
                if name.endswith("/"):
                    os.makedirs(target_path, exist_ok=True)
                    continue

                os.makedirs(os.path.dirname(target_path), exist_ok=True)

                # 写文件
                with zf.open(info) as src, open(target_path, "wb") as dst:
                    dst.write(src.read())

    async def parse_and_prepare_files(self, request: Request, file: UploadFile, task_type: str, sub_task_type: str, feeder: str):
        #final_images_path = []
        #final_results = {}
        # ===========================
        # 模式 1：JSON 路径调用
        # ===========================
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="invalid json body:not a json")

            # 手动校验
            if "task_type" not in body:
                raise HTTPException(status_code=400, detail="invalid json body:no task_type")

            task_type = body["task_type"]
            if task_type not in IMG_TASK_TYPES and task_type not in SVG_TASK_TYPES:
                raise HTTPException(status_code=400, detail="invalid task_type")
            
            self.task_type = task_type

            sub_task_type = body["sub_task_type"] or ""
            self.sub_task_type = sub_task_type
            
            if task_type in IMG_TASK_TYPES:
                # 判断文件或目录
                image_path = os.path.abspath(body["image_path"])
                if not os.path.exists(image_path):
                    raise HTTPException(status_code=400, detail="image_path not found")

                if os.path.isfile(image_path):
                    if not image_path.lower().endswith(IMAGE_EXTS):
                        raise HTTPException(status_code=400, detail="file is not image.")
                    else:
                        self.final_images_path.append(image_path)
                elif os.path.isdir(image_path):
                    for f in sorted(os.listdir(image_path)):
                        if not f.lower().endswith(IMAGE_EXTS):
                            continue
                        img_path = os.path.join(image_path, f)
                        self.final_images_path.append(img_path)
                else:
                    # 特殊文件(设备文件、管道等)
                    raise HTTPException(status_code=400, detail="special file.")
            if task_type in SVG_TASK_TYPES:
                svg_path = os.path.abspath(body["svg_path"])
                if not os.path.isfile(svg_path) or not svg_path.lower().endswith(".svg"):
                    raise HTTPException(status_code=400, detail="file is not svg or file not found.")
                xml_path = os.path.abspath(body.get("xml_path", ""))
                if not os.path.isfile(xml_path) or not xml_path.lower().endswith(".xml"):
                    xml_path = ""
        # ===========================
        # 模式 2：文件上传
        # ===========================
        elif file and task_type:
            if task_type not in IMG_TASK_TYPES and task_type not in SVG_TASK_TYPES:
                raise HTTPException(status_code=400, detail="invalid task_type")
            
            if not file.filename:
                raise HTTPException(status_code=400, detail="file is empty")

            self.request_id = uuid.uuid4().hex
            self.request_dir = os.path.join(PROJECT_ROOT, "requests", self.request_id)
            os.makedirs(self.request_dir, exist_ok=True)
            
            self.task_type = task_type
            self.sub_task_type = sub_task_type
            # 保存文件到
            save_path = os.path.join(self.request_dir, file.filename)
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            # 如果是单张图片,解析
            if save_path.lower().endswith(IMAGE_EXTS):
                self.final_images_path.append(save_path)

            # 如果是 zip，解压
            if file.filename.lower().endswith(".zip"):
                extract_dir = os.path.join(self.request_dir, "extracted")
                os.makedirs(extract_dir, exist_ok=True)
                self.safe_extract_zip(save_path, extract_dir)
                self.final_images_path = self.collect_images(extract_dir)
            logger.debug(f"文件上传模式: task_type={task_type}, saved_path={save_path}")
        elif feeder and task_type:
            if task_type not in IMG_TASK_TYPES and task_type not in SVG_TASK_TYPES:
                raise HTTPException(status_code=400, detail="invalid task_type")
            self.task_type = task_type
            self.sub_task_type = sub_task_type
            logger.debug(f"馈线请求模式: task_type={task_type}, sub_task_type={sub_task_type}, feeder={feeder}")
            #这里还有一种处理方案,将一次请求分为两次,内部再调用一次请求
        else:
            raise HTTPException(status_code=400, detail="invalid request format")
        
        #if not self.final_images_path:
        #    raise HTTPException(status_code=400, detail="no valid images found")

    async def execute_task(self):
        """专门负责路由和调用显卡推理"""
        final_results = {}
        
        #工厂模式,根据 task_type 生成对应的业务实例
        match self.task_type:
            case "DeviceName":
                self.task_instance = DeviceName()
            case "Temperature":
                self.task_instance = Temperature()
            case "PressureGaugeNeedle":
                self.task_instance = PressureGaugeNeedle()
            case "Nameplate":
                self.task_instance = Nameplate()
            case "PoleSwitch":
                self.task_instance = PoleSwitch()
            case "Transformer":
                self.task_instance = Transformer()
            case "变压器":
                self.task_instance = Transformer()
            case "杆塔编号":
                self.task_instance = PoleDeviceSN("PoleSN")
            case "开关编号":#包括刀闸
                self.task_instance = PoleDeviceSN("DeviceSN")
            case "DupCheck":
                self.task_instance = DupCheck(self.sub_task_type)
            #case "no_cross" | "self_cross" | "too_many_cross":
            #    self.task_instance = Cross(task_type, svg_path, xml_path)
            #case "leave_blank":
            #    self.task_instance = LeaveBlank(svg_path)
            case _:
                raise HTTPException(status_code=400, detail="invalid task_type")

        if self.task_type == "DupCheck":
            try:
                result = await asyncio.to_thread(self.task_instance.process)
                final_results["DupCheck"] = result
            except Exception as e:
                logger.exception(e)
                result = {"success": False, "error_message": str(e)}

        # 遍历图片，丢进线程池执行
        for img in self.final_images_path:
            try:
                # 调用底层任务类的处理方法
                result = await asyncio.to_thread(self.task_instance.process, img)
            except Exception as e:
                logger.exception(e)
                result = {"success": False, "image": img, "error_message": str(e)}
                
            final_results[os.path.basename(img)] = result
            
        return final_results

    def cleanup_all(self):
        """统一打扫战场"""
        threshold_percent = getattr(config_manager, 'disk_usage_threshold_percent', 90)
        disk_full = self.is_disk_full(PROJECT_ROOT, threshold_percent)
        if not disk_full:
            return
        
        #清理入参：删除本次请求上传的所有原始图片和ZIP解压文件夹
        if self.request_id and self.request_dir:
            if os.path.exists(self.request_dir):
                logger.warning(f"磁盘满负荷，开始清理本次请求资源: {self.request_id}")
                shutil.rmtree(self.request_dir, ignore_errors=True)
            
        #清理出参：让业务类自己清理生成的result目录
        if self.task_instance:
            self.task_instance.cleanup()