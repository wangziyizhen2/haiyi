import os
import sys
import threading
import logging
from datetime import datetime
from common.ConfigProcessor import config_manager

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
RESULT_ROOT = os.path.join(PROJECT_ROOT, "results")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

logger = logging.getLogger("gpro7")

#在 import paddleocr 之前设置环境变量


os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
if config_manager.device == "cpu":
    logger.info("====== OCRProcessor: 当前为 CPU 模式，已提前注入底层环境变量 ======")
    os.environ["FLAGS_enable_pir_api"] = "0"
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["FLAGS_cudnn_deterministic"] = "1"
else:
    logger.info(f"====== OCRProcessor: 当前为 {config_manager.device.upper()} 模式 ======")

#安全导入 Paddle 框架了
import paddle
from paddleocr import PaddleOCR

class OCRProcessor:
    concurrency_lock = threading.Semaphore(config_manager.concurrency_count)  # 根据配置控制并发数
    def __init__(self, type="default"):
        #JIT 注入：此时 Paddle 框架已合法初始化
        if os.environ.get("FLAGS_use_mkldnn") == "0":
            try:
                import paddlex.inference.utils.misc as px_misc
                import paddlex.inference.utils.pp_option as pp_option
                px_misc.is_mkldnn_available = lambda: False
                pp_option.is_mkldnn_available = lambda: False
                logger.info(f"[{type}] 成功 JIT 拦截 PaddleX 底层引擎, 强制禁用 MKLDNN 加速！")
            except Exception as e:
                pass
        # ==========================================

        if type == "default":
            self.ocr = PaddleOCR(
                device=config_manager.device,  # 从配置管理器读取设备设置
                text_detection_model_name="PP-OCRv5_server_det",
                text_detection_model_dir=f"{PROJECT_ROOT}/models/Ocr/PP-OCRv5_server_det_infer",
                text_recognition_model_name="PP-OCRv5_server_rec",
                text_recognition_model_dir=f"{PROJECT_ROOT}/models/Ocr/PP-OCRv5_server_rec_infer",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                cpu_threads=config_manager.cpu_threads,
            )
        
        if type == "Nameplate":
            self.ocr = PaddleOCR(
                device=config_manager.device,  # 从配置管理器读取设备设置
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_detection_model_dir=f"{PROJECT_ROOT}/models/Ocr/PP-OCRv5_mobile_det_infer",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                text_recognition_model_dir=f"{PROJECT_ROOT}/models/Ocr/PP-OCRv5_mobile_rec_infer",

                # 铭牌场景特有参数
                text_det_limit_type='max',
                text_det_limit_side_len=1088,
                text_det_box_thresh=0.1,
                text_det_thresh=0.1,

                # 性能优化：关闭不必要的后处理 
                #把这几个False加上,不然初始化的时候会去默认下载一些模型
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                cpu_threads=config_manager.cpu_threads,
            )

        #执行一次空白识别
        with self.concurrency_lock:
            results = self.ocr.predict(f"{CURRENT_DIR}/warmup.png")
            if results: #执行一次保存，触发字体下载和渲染缓存编译
                for res in results:
                    # 随便存一个临时文件，之后操作系统会被覆盖或丢弃
                    res.save_to_img(f"{CURRENT_DIR}/warmup_test_result.jpg")
                    res.save_to_json(f"{CURRENT_DIR}/warmup_test_result.json")
        logger.info("OCRProcessor 预热完成，初始识别与渲染就绪.初始化完成")

    def predict(self, img_input):
        """
        直接暴露预测接口
        :param img_input: 图片路径 (str) 或 numpy 数组
        :return: PaddleOCR 的原始结果对象
        """
        try:
            with self.concurrency_lock:
                return self.ocr.predict(input=img_input)
        except Exception as e:
            logger.error(f"[NameplateOCR] 预测失败：{e}", exc_info=True)
            return None

    def run_ocr_from_memory(self, task_type, img_ndarray, original_path, time_str):
        """
        img_ndarray: 内存中的图片矩阵 (yellow_roi_arr)
        original_path: 原始图片的绝对路径 (用于提取文件名生成目录)
        """
        if img_ndarray is None:
            return False

        # 1. 路径逻辑复用
        img_filename = os.path.basename(original_path)
        img_base, img_ext = os.path.splitext(img_filename)

        # 逻辑处理：DeviceName 命名规则
        if task_type == "DeviceName":
            raw_name = img_base.replace("_YellowOnly", "") if "_YellowOnly" in img_base else img_base
            result_name = f"{img_base}RegResult" if "_YellowOnly" in img_base else f"{img_base}_RegResult"
        else:
            raw_name = img_base
            result_name = f"{img_base}_RegResult"

        # 创建输出目录
        image_root = os.path.join(RESULT_ROOT, task_type, time_str, raw_name)
        out_dir = os.path.join(image_root, result_name)
        os.makedirs(out_dir, exist_ok=True)

        try:
            # 2. 核心改变：直接预测内存矩阵
            # 注意：这里调用的是 self.ocr.predict，它通常返回结果对象列表
            with self.concurrency_lock:
                results = self.ocr.predict(input=img_ndarray)

        except Exception as e:
            logger.error(f"[ERROR] OCR内存识别失败: {original_path} -> {e}")
            return False

        # 3. 保存逻辑
        for res in results:
            img_out = os.path.join(out_dir, f"{img_base}_result{img_ext}")
            json_out = os.path.join(out_dir, f"{img_base}_result.json")

            # 使用自带的保存方法 (如果 res 支持)
            # 这里的 img_out 会保存带有检测框的可视化图
            res.save_to_img(img_out)
            res.save_to_json(json_out)
            
            # 额外加一步：保存那张置白后的黄色区域原图 (可选，用于对比)
            # cv2.imwrite(os.path.join(out_dir, f"{img_base}_YellowROI{img_ext}"), img_ndarray)

        return True

    def run_ocr(self, task_type, img_path, time_str, save_flag=0):
        # 将原来的 process_one_image 逻辑移到这里
        img_path = os.path.abspath(img_path)

        if not img_path.lower().endswith(IMAGE_EXTS):
            logger.error(f"[SKIP] 非图片文件: {img_path}")
            return False

        img_filename = os.path.basename(img_path)
        img_base, img_ext = os.path.splitext(img_filename)

        if task_type == "DeviceName":
            # 还原原始图片名（去掉 _YellowOnly）
            if "_YellowOnly" in img_base:
                raw_name = img_base.replace("_YellowOnly", "")
                result_name = f"{img_base}RegResult"
            else:
                raw_name = img_base
                result_name = f"{img_base}_RegResult"
        else:
            raw_name = img_base
            result_name = f"{img_base}_RegResult"

        # results/[task_type]/[time_str]/[img_name]/
        if save_flag == 0:
            image_root = os.path.join(RESULT_ROOT, task_type, time_str, raw_name)
        else:
            image_path = os.path.dirname(img_path)
            image_root = image_path
        os.makedirs(image_root, exist_ok=True)

        # RegResult 目录
        out_dir = os.path.join(image_root, result_name)
        os.makedirs(out_dir, exist_ok=True)

        try:
            with self.concurrency_lock:
                results = self.ocr.predict(input=img_path)

        except Exception as e:
            logger.error(f"[ERROR] OCR失败: {img_path} -> {e}")
            return False

        for res in results:
            img_out = os.path.join(out_dir, f"{img_base}_result{img_ext}")
            json_out = os.path.join(out_dir, f"{img_base}_result.json")

            res.save_to_img(img_out)
            res.save_to_json(json_out)

        return True
    
ocr_manager = OCRProcessor()
nameplate_ocr_manager = OCRProcessor("Nameplate")