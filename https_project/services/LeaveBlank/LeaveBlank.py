import xml.etree.ElementTree as ET
from xml.dom import minidom
import re
import os
import shutil
import cairosvg
import cv2
import numpy as np
import random  # 新增，用于生成15位随机数
import logging
logger = logging.getLogger("gpro7")
from services.BaseTask.BaseTask import BaseTask
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
COMMON_DIR = os.path.join(PROJECT_ROOT, "common")

GRID_SIZE = 5

class LeaveBlank(BaseTask):
    def check_blank(self, child_png_base_name, file_path, png_dir):
        # 用二进制方式读取中文路径的文件，再交给 OpenCV 解码
        with open(file_path, "rb") as f:
            data = f.read()
        image_array = np.frombuffer(data, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            logger.error("读取失败，请检查文件是否存在或损坏:", file_path)
            return []
        
        h, w = image.shape[:2]
        # 拷贝一份用于画框
        bgr = image.copy()

        # === 3. 切 nxn ===
        cell_h = h // GRID_SIZE
        cell_w = w // GRID_SIZE

        blank_count = 0
        blank_count_flag = 1
        # 设置一个list用来记录所有空白区域的编号
        blank_list = []

        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                y1, y2 = i * cell_h, (i + 1) * cell_h
                x1, x2 = j * cell_w, (j + 1) * cell_w
                cell = image[y1:y2, x1:x2]

                # 转灰度
                gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

                # --- 1. 白色比例 ---
                _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
                white_pixels = np.sum(thresh == 255)
                total_pixels = cell.shape[0] * cell.shape[1]
                white_ratio = white_pixels / total_pixels

                # --- 2. 边缘数量 ---
                edges = cv2.Canny(gray, 100, 200)
                edge_pixels = np.sum(edges > 0)

                # --- 3. 判定逻辑 ---
                is_blank = False
                if white_ratio > 0.9 and edge_pixels < 10000:  # 两个条件同时满足
                    is_blank = True
            
                # 如果是空白，就画蓝框
                if is_blank:
                    blank_count += 1
                    blank_list.append(blank_count_flag)
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 0, 0), 40)
                blank_count_flag += 1

        # === 4. 保存/显示结果 ===
        save_path = f"{png_dir}/{child_png_base_name}_result.png"

        # 使用 os.fsencode 转换为字节路径并保存
        encoded_path = os.fsencode(save_path)
        success, encoded_image = cv2.imencode(".png", bgr)
        if success:
            with open(encoded_path, "wb") as f:
                f.write(encoded_image.tobytes())
        else:
            logger.error("Error: Failed to encode image.")
        
        return blank_list


    def svg_handle(self, root, tree, split_svg_dir, base_name, png_dir):
        all_svgareas = []
        all_blank_points = []
        
        #找到 id 为 "PrintFrame_Layer" 的 <g> 元素
        frame_layer = root.find(".//{http://www.w3.org/2000/svg}g[@id='PrintFrame_Layer']")
        if frame_layer is None:
            return all_svgareas, all_blank_points

        lines = frame_layer.findall("{http://www.w3.org/2000/svg}line")
        
        lines_data = []
        temp_data = []
        count = 1

        # 解析每一行的属性
        for line in lines:
            stroke = line.get('stroke')
            match = re.search(r'rgb\((\d+),(\d+),(\d+)\)', stroke)
            if match:
                r, g, b = match.groups()
            else:
                continue
                
            if r != "255":
                continue
                
            temp_data.append({
                'x1': float(line.get('x1')),
                'y1': float(line.get('y1')),
                'x2': float(line.get('x2')),
                'y2': float(line.get('y2'))
            })
            line.set('stroke', 'rgb(255,255,255)')
            
            if count == 4:
                min_x = min(line["x1"] for line in temp_data)
                min_y = min(line["y1"] for line in temp_data)
                max_x = max(line["x2"] for line in temp_data)
                max_y = max(line["y2"] for line in temp_data)
                lines_data.append({"min_x":min_x, "min_y":min_y, "max_x":max_x, "max_y":max_y})
                
                temp_data = []
                count = 1
            else:
                count += 1
                
        svg_count = 1
        for lines in lines_data:
            min_x = float(lines["min_x"])
            min_y = float(lines["min_y"])
            max_x = float(lines["max_x"])
            max_y = float(lines["max_y"])
            new_width = max_x - min_x
            new_height = max_y - min_y
            new_viewBox = f"{min_x} {min_y} {new_width} {new_height}"
            
            root.set('viewBox', new_viewBox)
            root.set('width', str(new_width))
            root.set('height', str(new_height))

            # 收集当前区域信息
            all_svgareas.append({
                "x": min_x,
                "y": min_y,
                "width": new_width,
                "height": new_height
            })

            child_file_name = f"{split_svg_dir}/{base_name}_{svg_count}.svg"
            tree.write(child_file_name)
            
            child_image_path = f"{png_dir}/{base_name}_{svg_count}.png"
            try:
                cairosvg.svg2png(url=child_file_name, write_to=child_image_path, dpi=300, scale=2)
            except Exception as e:
                logger.error(f"high dpi failed: {e}")
                try:
                    cairosvg.svg2png(url=child_file_name, write_to=child_image_path, dpi=150, scale=0.5)
                except Exception as e2:
                    all_blank_points.append([])
                    svg_count += 1
                    continue
            
            # 收集该图片的空白区域点
            blank_list = self.check_blank(f"{base_name}_{svg_count}", child_image_path, png_dir)
            all_blank_points.append(blank_list)
            
            svg_count += 1
            
        return all_svgareas, all_blank_points


    def get_svg_result(self, check_svg_dir, file_name, all_svgareas, all_blank_points):
        check_path = f"{check_svg_dir}/{file_name}"
        
        # 提前注册命名空间，保证重写时原汁原味
        ET.register_namespace('', "http://www.w3.org/2000/svg")
        ET.register_namespace('xlink', "http://www.w3.org/1999/xlink")
        ET.register_namespace('cge', "http://iec.ch/TC57/2005/SVG-schema#")

        check_tree = ET.parse(check_path)
        check_root = check_tree.getroot()
        
        # 【格式化技巧 1】确保新的 <g> 不会和上一个标签粘在一行
        if len(check_root) > 0:
            check_root[-1].tail = "\n"
        
        # 创建一个根节点 <g id="LeaveBlank">
        leave_blank_g = ET.SubElement(check_root, "g", {"id": "LeaveBlank"})
        
        # 【格式化技巧 2】设置总 <g> 的前后换行
        leave_blank_g.text = "\n  "  # 标签内部第一个子元素前的缩进
        leave_blank_g.tail = "\n"    # 标签闭合后的换行
        
        result_json_array = []
        has_children = False

        for i in range(len(all_blank_points)):
            for j in range(len(all_blank_points[i])):
                has_children = True
                width = all_svgareas[i]["width"]
                height = all_svgareas[i]["height"]

                cell_width = width / GRID_SIZE
                cell_height = height / GRID_SIZE

                rect_index = all_blank_points[i][j]

                row = (rect_index - 1) // GRID_SIZE
                col = (rect_index - 1) % GRID_SIZE

                x1 = col * cell_width + all_svgareas[i]["x"]
                y1 = row * cell_height + all_svgareas[i]["y"]
                x2 = (col + 1) * cell_width + all_svgareas[i]["x"]
                y2 = (row + 1) * cell_height + all_svgareas[i]["y"]

                points = f"{x1},{y1} {x2},{y1} {x2},{y2} {x1},{y2} {x1},{y1}"

                # 生成 15 位的随机数字符串
                random_id = str(random.randint(10**14, 10**15 - 1))

                # 在 <g id="LeaveBlank"> 内部创建一个以随机数为 id 的子 <g>
                inner_g = ET.SubElement(leave_blank_g, "g", {"id": random_id})
                
                # 【格式化技巧 3】设置内部 <g> 的缩进
                inner_g.text = "\n    "  # 内部包含 polyline 的缩进 (4个空格)
                inner_g.tail = "\n  "    # 内部 <g> 闭合后的换行 (对齐到外层的 2个空格)
                
                # 在子 <g> 中放入 polyline
                poly = ET.SubElement(inner_g, "polyline", {
                    "points": points,
                    "stroke": "rgb(13,23,171)",
                    "fill": "none",
                    "stroke-width": "2"
                })
                
                # 【格式化技巧 4】设置 polyline 闭合后的换行
                poly.tail = "\n  "  # 将 </g> 闭合标签推到正确的位置 (缩进2个空格)
                
                # 组装返回给前端的 JSON 数据
                result_json_array.append({
                    "svgId": random_id,
                    "objectName": "",
                    "objectId": "",
                    "objectType": ""
                })

        # 如果没有任何空白区域，修正空 <g> 的显示
        if not has_children:
            leave_blank_g.text = ""

        # 手动写入带有双引号的标准 xml 声明
        xml_str = ET.tostring(check_root, encoding="utf-8", xml_declaration=False).decode("utf-8")
        with open(check_path, "w", encoding="utf-8") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write(xml_str)
            
        return result_json_array

    def handle_one(self, file_path) -> list:
        if not os.path.isfile(file_path) or not file_path.lower().endswith(".svg"):
            return {
                    "success": False,
                    "result": [],
                    "error_message": "file is not svg."
                }
        src_file = file_path
        file_name = os.path.basename(file_path)
        base_name = os.path.splitext(file_name)[0]
        dir_path  = os.path.dirname(file_path)
        
        check_svg_dir = f"{dir_path}/check"
        split_svg_dir = f"{dir_path}/split_svg"
        png_dir = f"{dir_path}/png"
        
        os.makedirs(check_svg_dir, exist_ok=True)
        os.makedirs(split_svg_dir, exist_ok=True)
        os.makedirs(png_dir, exist_ok=True)

        # 拷贝原文件
        shutil.copy2(src_file, check_svg_dir)
        
        # 提前注册命名空间再解析，防止 ns0 污染
        ET.register_namespace('', "http://www.w3.org/2000/svg")
        ET.register_namespace('xlink', "http://www.w3.org/1999/xlink")
        ET.register_namespace('cge', "http://iec.ch/TC57/2005/SVG-schema#")
        
        tree = ET.parse(file_path)
        root = tree.getroot()

        # 1. 拆解 SVG 并检测空白区域，返回相关数据字典和列表
        all_svgareas, all_blank_points = self.svg_handle(root, tree, split_svg_dir, base_name, png_dir)

        # 2. 根据收集的数据，修改拷贝后的 SVG 并获取结果 JSON
        result_json = self.get_svg_result(check_svg_dir, file_name, all_svgareas, all_blank_points)
        
        return result_json

    def process(self, svg_path: str) -> list:
        """直接返回 JSON 对象数组供外部 (如 FastAPI) 序列化调用"""
        result = self.handle_one(svg_path)
        return result