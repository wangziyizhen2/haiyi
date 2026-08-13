import os
import logging
import numpy as np

# 获取日志记录器
logger = logging.getLogger("gpro7")

# ================= 路径配置 =================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


class NameplateOCRProcessor:
    def __init__(self):
        # 完全自定义初始化，不受任何父类约束
        self.ocr = PaddleOCR(
            device="gpu:3",
            # device="gpu",
            text_detection_model_name="PP-OCRv5_server_det",
            text_detection_model_dir="/data/gjs/paddle_gpu/models/PP-OCRv5_server_det_infer",
            text_recognition_model_name="PP-OCRv5_server_rec",
            text_recognition_model_dir="/data/gjs/paddle_gpu/models/PP-OCRv5_server_rec_infer",

            # 铭牌场景特有参数
            text_det_limit_type='max',
            text_det_limit_side_len=1088,
            text_det_box_thresh=0.1,
            text_det_thresh=0.1,

            # 性能优化：关闭不必要的后处理
            # use_doc_orientation_classify=False,
            # use_doc_unwarping=False,
            # use_textline_orientation=False,
        )

        logger.info("NameplateOCRProcessor 初始化完成")

        # 执行一次空白识别
        results = self.ocr.predict(f"{CURRENT_DIR}/warmup.png")


    def predict(self, img_input):
        """
        直接暴露预测接口
        :param img_input: 图片路径 (str) 或 numpy 数组
        :return: PaddleOCR 的原始结果对象
        """
        try:
            return self.ocr.predict(input=img_input)
        except Exception as e:
            logger.error(f"[NameplateOCR] 预测失败：{e}", exc_info=True)
            return None


# 全局单例实例
nameplate_ocr_manager = NameplateOCRProcessor()