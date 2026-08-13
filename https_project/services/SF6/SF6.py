# 所有包
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import cv2
import math
import numpy as np
from pathlib import Path
from scipy import optimize
from collections import Counter
from PIL import Image, ExifTags
# import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import gc  # 垃圾回收模块
gc.collect()
gc.collect()

import json
import re
import logging
import sys
import traceback
from typing import List, Dict, Any, Optional, Tuple
import subprocess
import time

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))           # .../services/Temperature
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))      # .../project
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")                 # .../project/common


logger = logging.getLogger("gpro7")


# 调整图片亮度
def adjust_brightness_to_target(img, target_brightness):
    """
    将图像的平均 V 通道亮度调整到指定目标值（尽量接近）

    参数:
        img: BGR 图像 (numpy array)
        target_brightness: 目标平均亮度 (0～255)

    返回:
        调整后的 BGR 图像
    """
    # 转到 HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)

    current_brightness = np.mean(v)
    # logger.debug(f"当前平均亮度: {current_brightness:.1f}")
    # logger.debug(f"目标平均亮度: {target_brightness:.1f}")

    if abs(current_brightness - target_brightness) < 2:
        logger.debug("亮度已接近目标，无需调整")
        return img.copy()

    # 计算需要加/减的值
    delta = target_brightness - current_brightness

    # 应用调整，并限制在 [0, 255]
    v_new = np.clip(v + delta, 0, 255).astype(np.uint8)

    # 更新 V 通道
    hsv[:, :, 2] = v_new

    # 转回 BGR
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 验证结果（可选）
    # new_avg = np.mean(cv2.cvtColor(result, cv2.COLOR_BGR2HSV)[:, :, 2])
    # logger.debug(f"调整后实际平均亮度: {new_avg:.1f}")

    return result


# 数字识别
## paddleocr
# def _log_exception(extra: str = ""):
#     logger.debug(f"[OCR ERROR] {extra}\n{traceback.format_exc()}", file=sys.stderr)


# ocr = PaddleOCR(
#     device="cpu",
#     text_detection_model_name="PP-OCRv5_server_det",
#     text_detection_model_dir="/data/gjs/paddle_gpu/models/PP-OCRv5_server_det_infer",
#     text_recognition_model_name="PP-OCRv5_server_rec",
#     text_recognition_model_dir="/data/gjs/paddle_gpu/models/PP-OCRv5_server_rec_infer",
#     use_doc_orientation_classify=False,
#     use_doc_unwarping=False,
#     use_textline_orientation=False
# )
ocr = PaddleOCR(
    device="gpu",
    text_detection_model_name="PP-OCRv5_server_det",
    text_detection_model_dir=r"C:\Users\xxz\picture\paddle\model\PP-OCRv5_server_det_infer",
    text_recognition_model_name="PP-OCRv5_server_rec",
    text_recognition_model_dir=r"C:\Users\xxz\picture\paddle\model\PP-OCRv5_server_rec_infer",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)
def process_single(image_path: str):
    filename = os.path.basename(image_path)
    ocr_result = ocr.ocr(img=image_path)
    return ocr_result


# 找到数字的坐标
def find_num_zuobiao(words_infor):
    # word_index_all = []  # 数字索引
    num_all = []  # 数字
    word_zuobiao_all = []  # 数字的坐标
    for num in words_infor[0]['rec_texts']:
        if num in ['0.0','0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9','-0.1']:
            word_index = words_infor[0]['rec_texts'].index(num)  # 找到数字的位置
            word_zuobiao = words_infor[0]['dt_polys'][word_index]  # 找到数字的坐标
            # word_index_all.append(word_index)
            num_all.append(num)
            word_zuobiao_all.append(word_zuobiao)
        else:
            continue
    return num_all, word_zuobiao_all


# 画圆
def fit_circle(points):
    """
    用最小二乘法拟合圆
    points: 包含三个或更多点坐标的列表 [(x1,y1), (x2,y2), (x3,y3), ...]
    返回: (center_x, center_y, radius)
    """
    points = np.array(points)
    x = points[:, 0]
    y = points[:, 1]

    def calc_R(xc, yc):
        """计算每个点到圆心的距离"""
        return np.sqrt((x - xc) ** 2 + (y - yc) ** 2)

    def f_2(c):
        """最小二乘法误差函数"""
        Ri = calc_R(*c)
        return Ri - Ri.mean()

    # 使用三点计算初始圆心估计
    if len(points) == 3:
        x1, y1 = points[0]
        x2, y2 = points[1]
        x3, y3 = points[2]

        # 计算垂直平分线的交点作为初始圆心
        # 处理垂直线的情况
        if x2 - x1 != 0:
            ma = (y2 - y1) / (x2 - x1)
        else:
            ma = 1e10  # 大数近似无穷大

        if x3 - x2 != 0:
            mb = (y3 - y2) / (x3 - x2)
        else:
            mb = 1e10

        if ma != mb:  # 确保不是平行线
            center_x = (ma * mb * (y1 - y3) + mb * (x1 + x2) - ma * (x2 + x3)) / (2 * (mb - ma))
            center_y = (-1 / ma) * (center_x - (x1 + x2) / 2) + (y1 + y2) / 2 if ma != 0 else (-1 / mb) * (
                        center_x - (x2 + x3) / 2) + (y2 + y3) / 2
        else:
            center_x = np.mean(x)
            center_y = np.mean(y)

        # 计算初始半径
        initial_radius = np.sqrt((center_x - x1) ** 2 + (center_y - y1) ** 2)
        center_estimate = (center_x, center_y)
    else:
        center_estimate = (np.mean(x), np.mean(y))

    # 优化圆心坐标
    center, ier = optimize.leastsq(f_2, center_estimate)

    # 计算最终半径
    Ri = calc_R(*center)
    radius = Ri.mean()

    return center[0], center[1], radius


def get_image_orientation(img):
    """获取图片的EXIF方向信息"""
    try:
        exif = img._getexif()
        if exif is not None:
            for tag, value in exif.items():
                decoded = ExifTags.TAGS.get(tag, tag)
                if decoded == "Orientation":
                    return value
    except (AttributeError, KeyError, IndexError):
        pass
    return 1  # 默认方向


def apply_exif_orientation(img):
    """应用EXIF方向信息到图片，返回处理后的图片"""
    orientation = get_image_orientation(img)

    if orientation == 2:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    elif orientation == 3:
        return img.transpose(Image.ROTATE_180)
    elif orientation == 4:
        return img.transpose(Image.FLIP_TOP_BOTTOM)
    elif orientation == 5:
        return img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_270)
    elif orientation == 6:
        return img.transpose(Image.ROTATE_270)
    elif orientation == 7:
        return img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_90)
    elif orientation == 8:
        return img.transpose(Image.ROTATE_90)
    else:
        return img


def plot_circle_on_image_fixed(image_path, points, output_path=None):
    """
    修正版本：假设 points 是在“视觉正确方向”的图片上选取的
    因此只需校正图片方向，points 无需变换
    """

    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        logger.debug(f"错误: 找不到图片文件 '{image_path}'")
        return
    except Exception as e:
        logger.debug(f"错误: 无法读取图片 '{image_path}': {e}")
        return

    # 获取原始方向（仅用于校正图片）
    orientation = get_image_orientation(img)
    # logger.debug(f"EXIF方向: {orientation}")

    # 校正图片方向（得到人眼看到的正图）
    img_corrected = apply_exif_orientation(img)
    img_array = np.array(img_corrected)
    h, w = img_array.shape[:2]  # 注意：numpy 是 (height, width, ...)

    # 直接使用 points（不再变换！）
    # 拟合圆
    center_x, center_y, radius = fit_circle(points)
    return center_x, center_y, radius


def plot_without_exif_correction(image_path, points, output_path=None):
    """
    不处理EXIF的版本，用于对比
    """

    # 读取图片并转换为RGB（忽略EXIF）
    img = Image.open(image_path).convert('RGB')
    img_array = np.array(img)
    width, height = img.size

    # 拟合圆
    center_x, center_y, radius = fit_circle(points)

    return center_x, center_y, radius


# 构建霍夫圆
# ================================
# 第一步：加载图像并检测表盘
# ================================
def Hough_Circle(img_path):
    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法加载图像！请检查路径是否正确：{img_path}")
    logger.debug("✅ 图像加载成功！")

    # 转为灰度图，用于后续处理
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转为灰度图，减少计算量
    blurred = cv2.GaussianBlur(gray, (9, 9),
                               0)  # 高斯模糊降噪，减少图像噪声对圆检测的影响，(9, 9) - 高斯核大小，越大越模糊，一个二维高斯函数在 9×9 网格上的离散采样，每个像素的值被其周围9×9区域内像素的加权平均替代；0 - 标准差，0表示根据核大小自动计算

    # 先用 Canny，再形态学闭运算连接断裂边缘
    edges = cv2.Canny(blurred, 10, 100)  # 降低阈值，保留更多弱边缘

    # 形态学闭运算：连接断裂的边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,
                                                           9))  # 断裂边缘：○ ○ ○ ○   →   连接后：○○○○；椭圆核（MORPH_ELLIPSE）；矩形核（MORPH_RECT）；十字形核（MORPH_CROSS）；在这个5×5范围内，只有符合椭圆方程的位置为1，其余为0
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)  # 先膨胀后腐蚀，膨胀：让边缘变粗，连接相邻的断裂部分，腐蚀：让边缘恢复大致原有粗细，但连接处保持连接

    # 使用霍夫圆检测找到表盘（圆形）
    circles = cv2.HoughCircles(
        edges_closed,
        cv2.HOUGH_GRADIENT,
        dp=1,  # 分辨率参数，累加器分辨率与图像分辨率的反比；dp=1：与图像相同分辨率；dp=2：累加器分辨率是图像的一半
        minDist=10,  # 圆之间最小距离（像素），避免检测到重复的圆
        param1=20,  # Canny 边缘检测高阈值，值越大，检测到的边缘越少
        param2=20,  # 累加器阈值（越小越敏感）圆心检测阈值，值越小，检测到的圆越多（更敏感）；值越大，检测要求越严格
        minRadius=50,  # 最小圆半径
        maxRadius=500  # 最大圆半径
    )
    if circles is None:
        raise ValueError("❌ 未检测到表盘！请检查图像质量或调整参数。")
    else:
        # 取第一个检测到的圆作为表盘（返回的第一个圆是累加器值最高的，即最可能是真实圆的）
        circles = np.uint16(np.around(circles))
        cx, cy, r = circles[0][0]  # 表盘中心 (cx,cy)，半径 r
        logger.debug(f"表盘中心: ({cx}, {cy}), 半径: {r}")
        return cx, cy, r, gray


# 对图像剪裁
def crop_square_from_image(image_path, center_x, center_y, length):
    """
    从图像中裁剪出一个指定中心点和边长的正方形。

    :param image_path: 图像文件路径
    :param center_x: 正方形中心点的 x 坐标
    :param center_y: 正方形中心点的 y 坐标
    :param length: 正方形边长的一半
    :return: 裁剪后的正方形图像
    """
    # 读取图像
    img = cv2.imread(image_path)
    # if img is None:
    #     logger.debug("图像加载失败，请检查图像路径")
    #     return

    # 计算裁剪区域
    top_left_x = max(center_x - length, 0)
    top_left_y = max(center_y - length, 0)
    bottom_right_x = min(center_x + length, img.shape[1])
    bottom_right_y = min(center_y + length, img.shape[0])

    # 裁剪图像
    cropped_img = img[top_left_y:bottom_right_y, top_left_x:bottom_right_x]

    return cropped_img


# 提取表盘
def Extract_dial(img, cx, cy, r, wide):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 转为灰度图，减少计算量
    # 创建表盘内部掩膜（只关注圆内区域）  圆形掩膜 = 一个和原图一样大的黑白图，其中只有你想关注的圆形区域是白色的（255），其余全是黑色的（0）。
    mask_circle = np.zeros_like(gray, dtype=np.uint8)  # 创建全黑图像
    cv2.circle(mask_circle, (int(cx), int(cy)), int(r + wide * 3 / 5), 255,
               -1)  # 在圆内填充白色  -1表示画一个实心圆，0表示画一个默认线宽（通常为1）的圆圈，2表示画一个线宽为2的圆圈
    # cv2.circle(mask_circle, (int(cx), int(cy)), int(r+wide*0.8), 255, -1)  # 在圆内填充白色  -1表示画一个实心圆，0表示画一个默认线宽（通常为1）的圆圈，2表示画一个线宽为2的圆圈
    cv2.circle(mask_circle, (int(cx), int(cy)), int(r - wide / 3), 0, -1)  # 在圆内填充黑色  -1表示画一个实心圆
    # 在灰度图中，黑色指针是“暗”的 → 使用逆二值化提取暗区，阈值70：小于70的像素（暗）变为白色，大于70的像素（亮）变为黑色（普通二值化则反过来）
    _, mask_dark = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY_INV)  # 暗变白，亮变黑  【——是和python的约定，表示这个值不重要】
    # 只保留表盘内的暗区域（对两张二进制图像（掩码）进行逻辑与操作，获取它们的重叠区域）
    mask_needle = cv2.bitwise_and(mask_dark, mask_circle)  # 带数字的区域

    # 形态学操作：连接断点、去除噪声
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # 椭圆形卷积核
    mask_needle = cv2.morphologyEx(mask_needle, cv2.MORPH_CLOSE, kernel, iterations=1)  # 先膨胀后腐蚀，连接断开的区域
    mask_needle = cv2.morphologyEx(mask_needle, cv2.MORPH_OPEN, kernel,
                                   iterations=1)  # 先腐蚀后膨胀，去除小的噪声点【iterations表示执行的次数，iterations=1是标准操作；iterations>1：使用更大的结构元素效果（但不是简单重复），通常1-3次足够，过多会使物体形状失真】

    return mask_needle


# 计算角度排除下方标识（计算圆心和指针中心的连线与y轴的夹角，为了排除点位于下方范围内的干扰）
def angle_with_y_axis(A, B):
    """
    计算点 A 到点 B 的连线与 Y 轴的夹角（锐角，单位：度）

    参数:
        A: (x1, y1)
        B: (x2, y2)

    返回:
        angle_deg: 0 ～ 90 之间的角度（浮点数）
    """
    x1, y1 = A
    x2, y2 = B

    dx = x2 - x1
    dy = y2 - y1

    # 使用 atan2(|dx|, |dy|) 得到与 Y 轴的夹角（弧度）
    angle_rad = math.atan2(abs(dx), abs(dy))

    # 转换为角度
    angle_deg = math.degrees(angle_rad)

    return angle_deg


# 计算轮廓和圆心的夹角（这个夹角主要是轮廓最远的点与圆心的连线，和轮廓的中心和圆心的连线，这两条线的夹角。如果这个轮廓是指针的，那这个夹角一定很小）
def angle_at_A(A, B, C, return_acute=True):
    """
    计算 ∠BAC 的角度（单位：度）

    Parameters:
        A, B, C: array-like, 形如 [x, y]
        return_acute: bool, 是否返回锐角（<=90°）

    Returns:
        angle_deg: float, 角度值（度）
    """
    A = np.array(A)
    B = np.array(B)
    C = np.array(C)

    # 向量 AB 和 AC
    AB = B - A
    AC = C - A

    # 点积
    dot_product = np.dot(AB, AC)

    # 模长
    norm_AB = np.linalg.norm(AB)
    norm_AC = np.linalg.norm(AC)

    # 避免除零
    if norm_AB == 0 or norm_AC == 0:
        raise ValueError("A 与 B 或 A 与 C 重合，无法计算角度")

    # 夹角（弧度）
    cos_theta = dot_product / (norm_AB * norm_AC)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 防止数值误差，-1是下限，1是上限
    theta_rad = np.arccos(cos_theta)

    # 转角度
    theta_deg = np.degrees(theta_rad)

    if return_acute:
        # 锐角 = min(θ, 180 - θ)
        theta_deg = min(theta_deg, 180 - theta_deg)

    return theta_deg


# 轮廓检测
def Detect_contours(mask_needle, r):
    # 轮廓识别
    contours, _ = cv2.findContours(mask_needle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 筛选可能的指针轮廓：面积小但长宽比大
    line_all = []  # 计算对角线的长度
    Vertex_all = []  # 计算各个顶点的坐标
    area_per_all = []
    for cnt in contours:
        area = cv2.contourArea(cnt)  # 计算图像轮廓的面积
        x, y, w, h = cv2.boundingRect(cnt)  # 计算给定轮廓的最小外接矩形，返回左上角的坐标和矩形的宽度和高度
        area_per = area / (w * h)
        # 计算矩形四个顶点的坐标
        Vertex_1 = (x, y)
        Vertex_2 = (x + w, y)
        Vertex_3 = (x + w, y + h)
        Vertex_4 = (x, y + h)
        Vertex_center = (x + w / 2, y + h / 2)  # 防止最远的点偏差太大
        line_all.append(math.sqrt(w * w + h * h))  # 计算外接矩形的对角线的长度
        Vertex_all.append([Vertex_1, Vertex_2, Vertex_3, Vertex_4, Vertex_center])
        area_per_all.append(area_per)
    line_all_copy = line_all.copy()
    line_all.sort(reverse=True)  # 从大到小排序，排除大面积

    # 找到指针所在的轮廓索引
    pointer_all = []
    for pointer in line_all:
        if pointer > r * 0.4:  # 长度不能超过圆的半径的0.4
            continue
        else:
            pointer_all.append(pointer)  # 预计是指针

    # 排除角度错误的轮廓
    for contour in pointer_all:
        # logger.debug(contour)
        # 找到预计指针的轮廓
        needle_contour = contours[line_all_copy.index(contour)]
        # 计算预计指针的坐标（轮廓的中心点）
        centroid = np.mean(needle_contour, axis=(0, 1))  # 对第0维和第1维求均值，结果是 [x_mean, y_mean]
        # 面积占比
        area_per = area_per_all[line_all_copy.index(contour)]
        # A = (cx,cy)
        A = (center1[0], center1[1])
        B = (centroid[0], centroid[1])
        angle = angle_with_y_axis(A, B)  # 计算圆心和轮廓中心点的连线与y轴夹角
        # 轮廓外接矩形的四个顶点
        points = [
            Vertex_all[line_all_copy.index(contour)][0],
            Vertex_all[line_all_copy.index(contour)][1],
            Vertex_all[line_all_copy.index(contour)][2],
            Vertex_all[line_all_copy.index(contour)][3]
        ]
        E = (center1[0], center1[1])

        def distance(p, q):
            return math.hypot(p[0] - q[0], p[1] - q[1])

        distances = [distance(p, E) for p in points]

        idx_min = distances.index(min(distances))
        idx_max = distances.index(max(distances))

        nearest_point = points[idx_min]
        farthest_point = points[idx_max]

        # logger.debug("最近的点:", nearest_point)
        # logger.debug("最远的点:", farthest_point)
        Vertex_center = Vertex_all[line_all_copy.index(contour)][4]
        angle_jiao = angle_at_A(list(farthest_point), list(Vertex_center), [center1[0], center1[1]])
        if centroid[1] > center1[1] and angle <= 20:
            continue
        elif angle_jiao > 20:  # 30
            continue
        elif area_per < 0.3:  # 0.4 0.35
            continue
        else:
            logger.debug('夹角：', angle_jiao, '面积比', area_per)
            break

    # 假设 original_img 是你的原始图像（BGR 或灰度）
    # 如果是灰度图，可以转成 BGR 以便彩色绘制
    if len(mask_needle.shape) == 2:
        vis_img = cv2.cvtColor(mask_needle, cv2.COLOR_GRAY2BGR)
    else:
        vis_img = mask_needle.copy()

    # 绘制检测到的指针轮廓（绿色，线宽2）
    cv2.drawContours(vis_img, [needle_contour], -1, (0, 255, 0), 2)

    # 显示
    cv2.namedWindow('result', cv2.WINDOW_NORMAL)
    cv2.imshow('result', vis_img)
    # cv2.resizeWindow('result', 800, 600)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return needle_contour


# 选出第一个不为黑色和白色的颜色
def get_dominant_non_background_color(color_counter):
    """
    从颜色计数器中获取主导的非背景色（跳过 black/white）

    参数:
        color_counter: Counter 对象，例如 Counter({'black': 625, 'red': 84})

    返回:
        str: 最合适的颜色名称
    """
    # 获取按频率排序的颜色列表（从高到低）
    sorted_colors = color_counter.most_common()

    # 如果只有 black/white，直接返回最高频的
    all_bg = all(color in ('black', 'white') for color, _ in sorted_colors)
    if all_bg:
        return sorted_colors[0][0]

    # 否则，跳过 black/white，找第一个非背景色
    for color, count in sorted_colors:
        if color not in ('black', 'white'):
            return color

    # 理论上不会走到这里，但保险起见
    return sorted_colors[0][0]


# 延长指针，查看颜色
def get_pointer_color_and_draw(img_path, contour, center=None):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    if center is None:
        cx, cy = w // 2, h // 2
    else:
        cx, cy = center

    points = contour.reshape(-1, 2).astype(np.float32)
    # 计算每个点到中心的距离
    vecs = points - np.array([cx, cy])
    distances = np.linalg.norm(vecs, axis=1)
    farthest_idx = np.argmax(distances)
    farthest_point = points[farthest_idx]
    current_dist = distances[farthest_idx]

    # ✅ 关键：延长到比当前更远的位置（比如 1.8 倍）
    extend_factor = 1.1
    # extend_factor = 1.3
    radius = int(current_dist * extend_factor)

    # 单位方向向量
    unit_direction = vecs[farthest_idx] / current_dist
    # unit_direction = vecs / current_dist

    # 外推尖端位置
    tip_x = cx + unit_direction[0] * radius
    tip_y = cy + unit_direction[1] * radius

    # 采样颜色
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (int(tip_x), int(tip_y)), 15, 255, -1)
    y_coords, x_coords = np.where(mask == 255)

    if len(y_coords) == 0:
        color = 'unknown'
    else:
        bgr_pixels = img[y_coords, x_coords]

        def classify(bgr):
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            h, s, v = hsv
            if s < 30: return 'black'
            if (h <= 12 or h >= 165):
                return 'red'
            elif 20 <= h <= 35:
                return 'yellow'
            elif 50 <= h <= 120:
                return 'green'
            else:
                return 'white'

        colors = [classify(bgr) for bgr in bgr_pixels]
        logger.debug('指针尖端颜色：', Counter(colors))
        # color = Counter(colors).most_common(1)[0][0]
        color = get_dominant_non_background_color(Counter(colors))

    # 绘图
    cv2.line(img, (int(cx), int(cy)), (int(tip_x), int(tip_y)), (0, 255, 0), 2)
    cv2.circle(img, (int(tip_x), int(tip_y)), 5, (0, 0, 255), -1)
    cv2.circle(img, (int(farthest_point[0]), int(farthest_point[1])), 4, (255, 0, 0), -1)  # 标出最远点

    return img, color, (tip_x, tip_y)




def SF6(input_path: str) -> dict:
    result = {}

    # 读取图片
    # img_path = "D:/HaiYi/linux/yaqiangji/yaqiangjitupian/2.jpg"
    #img_path = 'D:/HaiYi/linux/yaqiangji/yaqiangjitupiantest/1_temp0204_highest_conf_crop.jpg'
    img_path = input_path
    img = cv2.imread(img_path)
    if img is None:
        return {
                "success": False,
                #"image": img_path,
                "result": [],
                "error_message": "imge not found."
        }

    # # 调整图片亮度，把平均亮度调到 120
    adjusted = adjust_brightness_to_target(img, target_brightness=125)
    # # adjusted = dual_picture(img)
    cv2.imwrite('cropped_gauge.jpg', adjusted)
    img_path = 'cropped_gauge.jpg'
    img = cv2.imread(img_path)

    # 识别图片里的数字
    words_infor = process_single(img_path)

    # 找到数字的坐标
    num_all, word_zuobiao_all = find_num_zuobiao(words_infor)
    logger.debug('识别到的数字是：', num_all)

    # 判断是否可以画圆
    if len(num_all) >= 3:
        # 计算数字的框的中心点
        num_juxing_centers = np.array([np.mean(rect, axis=0) for rect in word_zuobiao_all])
        num_juxing_points = [tuple(num_juxing_centers[0]), tuple(num_juxing_centers[1]), tuple(num_juxing_centers[2])]
        # 以三个数字为圆上的点画圆
        center1 = plot_circle_on_image_fixed(
            image_path=img_path,
            points=num_juxing_points
        )
        wide = word_zuobiao_all[0][2][1] - word_zuobiao_all[0][1][1]
        # 画出表盘
        mask_needle = Extract_dial(img, center1[0], center1[1], center1[2], wide)
        # 画出轮廓
        needle_contour = Detect_contours(mask_needle, center1[2])
    else:
        # 识别霍夫圆
        cx, cy, r, gray = Hough_Circle(img_path)
        # 剪裁图片
        if 3 * r <= cx and 3 * r <= cy:
            cropped_image = crop_square_from_image(img_path, cx, cy, 2 * r)
        elif 2 * r > cx or 2 * r > cy:
            cropped_image = crop_square_from_image(img_path, cx, cy, r)
        else:
            cropped_image = crop_square_from_image(img_path, cx, cy, 2 * r)
        if cropped_image is not None:
            cv2.imwrite(img_path, cropped_image)  # 存储剪裁后的新图
            words_infor_new = process_single(img_path)  # 识别新图里的数字
            num_all_new, word_zuobiao_all = find_num_zuobiao(words_infor_new)  # 查看识别的数字
            if len(num_all_new) < 3:
                logger.debug('无法识别')
            else:
                logger.debug('识别到的数字是：', num_all_new)

                num_juxing_centers = np.array([np.mean(rect, axis=0) for rect in word_zuobiao_all])
                num_juxing_points = [tuple(num_juxing_centers[0]), tuple(num_juxing_centers[1]),
                                    tuple(num_juxing_centers[2])]
                center1 = plot_circle_on_image_fixed(
                    image_path=img_path,
                    points=num_juxing_points
                )

                wide = word_zuobiao_all[0][2][1] - word_zuobiao_all[0][1][1]
                img = cv2.imread(img_path)
                mask_needle = Extract_dial(img, center1[0], center1[1], center1[2], wide)
                needle_contour = Detect_contours(mask_needle, center1[2])
        else:
            logger.debug('剪裁失败，无法识别数字')

    # 指针指向颜色识别
    center = (center1[0], center1[1])  # 中心
    new_img, color, pos = get_pointer_color_and_draw(img_path, needle_contour, center=center)
    logger.debug(f"指向颜色: {color}")
    # 显示结果图像
    cv2.namedWindow('Result', cv2.WINDOW_NORMAL)
    cv2.imshow("Result", new_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    gc.collect()
    gc.collect()
    
    #使用 time_ns() 并转换为毫秒
    timestamp_ms = time.time_ns() // 1_000_000
    time_str = str(timestamp_ms)
    #logger.debug(time_str)

    img_path = input_path
    result = process_single(img_path, time_str)
    return result