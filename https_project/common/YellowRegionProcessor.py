import cv2
import numpy as np
import os
import threading
import logging

# =========================
# 日志
# =========================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))      # .../type/DeviceName
PROJECT_ROOT = os.path.dirname(CURRENT_DIR) # .../project
LOG_DIR = PROJECT_ROOT                                       # 日志统一放在 project 根

logger = logging.getLogger("gpro7")

class YellowRegionProcessor:
    def __init__(self, scale_width=1000, min_area=800, padding=35):
        self.scale_width = scale_width
        self.min_area = min_area
        self.padding = padding
        
        # 预设颜色空间 (HSV: 黄色范围)
        self.lower_yellow = np.array([18, 70, 70])
        self.upper_yellow = np.array([40, 255, 255])
        
        # 预创建形态学核，省去重复创建开销
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        logger.info("YellowRegionProcessor 初始化完成")

    def _async_save(self, path, image):
        """使用内存编码方式保存图片，完美支持中文路径"""
        try:
            # 获取后缀名 (例如 .jpg)
            ext = os.path.splitext(path)[1]
            # 先在内存中编码图片
            success, img_encode = cv2.imencode(ext, image)
            if success:
                # 使用 Python 原生 open 写入，它能正确处理 Linux 下的中文路径
                with open(path, 'wb') as f:
                    f.write(img_encode)
            else:
               logger.warning(f"save YellowOnly failed...")
        except Exception as e:
            logger.error(f"DEBUG SAVE ERROR: {e}")


    def extract_yellow_to_ndarray(self, image_path, time_str):
        """
        核心方法：输入路径，直接返回置白处理后的 numpy 矩阵
        """
        img = cv2.imread(image_path)
        if img is None:
            return False, None

        h_orig, w_orig = img.shape[:2]
        
        # --- 步骤 1: 快速定位 (小图计算) ---
        scale = self.scale_width / w_orig
        small = cv2.resize(img, (self.scale_width, int(h_orig * scale)))
        
        hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask_small = cv2.inRange(hsv_small, self.lower_yellow, self.upper_yellow)
        
        contours, _ = cv2.findContours(mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, None

        # 找到所有符合面积条件的轮廓的全局包围盒
        x_min, y_min, x_max, y_max = w_orig, h_orig, 0, 0
        found_valid = False
        area_threshold = self.min_area * (scale ** 2)

        for cnt in contours:
            if cv2.contourArea(cnt) < area_threshold:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            x_min, y_min = min(x_min, int(x/scale)), min(y_min, int(y/scale))
            x_max, y_max = max(x_max, int((x+w)/scale)), max(y_max, int((y+h)/scale))
            found_valid = True

        if not found_valid:
            return False, None

        # --- 步骤 2: 局部原图裁剪 ---
        x1, y1 = max(0, x_min - self.padding), max(0, y_min - self.padding)
        x2, y2 = min(w_orig, x_max + self.padding), min(h_orig, y_max + self.padding)
        
        roi_img = img[y1:y2, x1:x2].copy()
        
        # --- 步骤 3: 精准置白 (仅在 ROI 区域) ---
        roi_hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
        roi_mask = cv2.inRange(roi_hsv, self.lower_yellow, self.upper_yellow)
        
        # 闭运算连接文字缝隙
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, self.kernel)

        # 背景刷白
        white_bg = np.ones_like(roi_img) * 255
        # 核心：将非黄色区域替换为白色
        final_roi = np.where(roi_mask[:, :, None] == 255, roi_img, white_bg)
        

        #创建线程保存中间结果
        # 构造保存目录
        img_name = os.path.splitext(os.path.basename(image_path))[0]
        img_post = os.path.splitext(os.path.basename(image_path))[1]
        out_dir = os.path.join(PROJECT_ROOT, "results", "DeviceName", time_str, img_name)
        #os.makedirs(out_dir, exist_ok=True)

        #cv2.imwrite("/data/gjs/project/gjs_https_project/aaa/1.jpg", final_roi)

        # 开启线程保存最终 ROI
        t1 = threading.Thread(target=self._async_save, args=(os.path.join(out_dir, f"{img_name}_YellowOnly{img_post}"), final_roi))
        # 开启线程保存遮罩 (对比查看为什么文字被切了)
        #t2 = threading.Thread(target=self._async_save, args=(os.path.join(debug_dir, "roi_mask.jpg"), roi_mask))
        
        t1.start()
        
        return True, final_roi
    
yellow_manager = YellowRegionProcessor()