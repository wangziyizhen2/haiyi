import xml.etree.ElementTree as ET
import re
import os
#import cairosvg
#import cv2
import numpy as np
#import math
import json
import copy
import sys
import logging
from services.BaseTask.BaseTask import BaseTask

logger = logging.getLogger("gpro7")

#实现多个检测功能：
#1、检测两条线交叉没有交叉点。
#2、检测异常交叉点，比如两条线交叉，但是交叉点却在另一个地方，比如只在单条线上。这里也有一种情况，单条线没有和任何线有交叉，但是这条单线也有交叉点。
#3、检测交叉点过多，此时判断出交叉点，需要去掉2中的异常交叉点。

# ==========================================
# 辅助函数：格式化输出单个元数据为要求的 JSON 格式
# ==========================================

class Cross(BaseTask):
    def format_meta_to_json(self, meta, label, message):
        return {
            "svgId": meta.get("g_id", ""),
            "objectName": meta.get("ObjectName", ""),
            "objectId": meta.get("ObjectID", ""),
            "objectType": meta.get("PSRType", ""),
            "label": label,
            "message": message
        }

    def parse_points(self, points_str):
        pts = [tuple(map(float, p.split(','))) for p in points_str.strip().split()]
        segs = []
        for i in range(len(pts)-1):
            segs.append([pts[i], pts[i+1]])
        return segs  # 返回一个大list，包含多个线段

    def parse_path(self, d_str):
        d_str = d_str.replace('M', 'L')  # 把 M 当作 L 处理
        parts = d_str.split('L')[1:]
        pts = [tuple(map(float, p.strip().split(','))) for p in parts if p.strip()]
        segs = []
        for i in range(len(pts)-1):
            segs.append([pts[i], pts[i+1]])
        return segs

    def line_intersection(self, seg1, seg2):
        (x1, y1), (x2, y2) = seg1
        (x3, y3), (x4, y4) = seg2
        
        def cross(xa, ya, xb, yb):
            return xa * yb - xb * ya
        
        denom = cross(x2 - x1, y2 - y1, x4 - x3, y4 - y3)
        if abs(denom) < 1e-9:  # 平行或重叠
            return None
        
        t = cross(x3 - x1, y3 - y1, x4 - x3, y4 - y3) / denom
        u = cross(x3 - x1, y3 - y1, x2 - x1, y2 - y1) / denom
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            # 在两条线段范围内
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            return (x, y)
        return None


    #两条线交叉但是没有交叉点
    def handle_no_cross(self, svg_data, all_cross, arch_cross, point_to_meta) -> list:
        if len(all_cross) == 0:
            return []
        
        no_cross = []
        for i in range(len(all_cross)):
            cross_flag = False
            for j in range(len(arch_cross)):
                if all_cross[i] == arch_cross[j]:
                    cross_flag = True
                    break
            if cross_flag == False:
                no_cross.append(all_cross[i])
        
        if len(no_cross) == 0:
            return []
        
        result_json_array = []
        seen_svg_ids = set() # 去重集合
        
        for i in range(len(no_cross)):
            x,y = no_cross[i]
            ET.SubElement(svg_data.root, "rect", {
                                "x": str(x-10),
                                "y": str(y-10),
                                "width": "20",
                                "height": "20",
                                "stroke": "rgb(241,65,165)",
                                "fill": "none"
                            })
                            
            # 查表组装 JSON
            for meta in point_to_meta.get(no_cross[i], []):
                g_id = meta.get("g_id")
                if g_id and g_id not in seen_svg_ids:
                    result_json_array.append(self.format_meta_to_json(meta, "xmlSvgParamsRule", "两条线交叉但是没有交叉点"))
                    seen_svg_ids.add(g_id)

        new_file_name = f"{svg_data.dir_path}/check/{svg_data.base_name}_no_cross.svg"
        svg_data.tree.write(new_file_name)
        
        return result_json_array
        

    #自交叉点，即一条线出来一个圆弧
    def handle_self_cross(self, svg_data, self_cross) -> list:
        if len(self_cross) == 0:
            return []
            
        result_json_array = []
        seen_svg_ids = set()
        
        for i in range(len(self_cross)):
            arch, meta = self_cross[i] # 提取绑定的 arch 和 meta
            start_x = arch[0][0]
            start_y = arch[0][1]
            end_x   = arch[1][0]
            end_y   = arch[1][1]
            x = (start_x + end_x)/2
            y = (start_y + end_y)/2
            ET.SubElement(svg_data.root, "rect", {
                            "x": str(x-10),
                            "y": str(y-10),
                            "width": "20",
                            "height": "20",
                            "stroke": "rgb(255,153,18)",
                            "fill": "none"
                        })
                        
            # 组装 JSON
            g_id = meta.get("g_id")
            if g_id and g_id not in seen_svg_ids:
                result_json_array.append(self.format_meta_to_json(meta, "xmlSvgParamsRule", "自交叉点，即一条线出来一个圆弧"))
                seen_svg_ids.add(g_id)
                
        new_file_name = f"{svg_data.dir_path}/check/{svg_data.base_name}_self_cross.svg"
        svg_data.tree.write(new_file_name)
        
        return result_json_array
    
    
    #交叉点过多
    def handle_too_many_cross(self, svg_data, arch_cross, point_to_meta) -> list:
        if len(arch_cross) <= 1:
            return []
            
        arch_cross_map = {}
        for i in range(len(arch_cross)):
            arch_cross_map[arch_cross[i]] = 0
        
        many_count_flag = 1  #从1开始，0是默认的，代表这个点不和其他点交叉点过多
        for point,value in arch_cross_map.items():
            x,y = point
            for point_other,value_other in arch_cross_map.items():
                x_other,y_other = point_other
                if x == x_other and y == y_other:
                    continue
                x_diff_n = x - x_other
                y_diff_n = y - y_other
                x_diff = abs(x_diff_n)
                y_diff = abs(y_diff_n)
                if x_diff <= 200 and y_diff <= 200:
                    if value == 0 and value_other == 0:
                        arch_cross_map[point]       = many_count_flag
                        arch_cross_map[point_other] = many_count_flag
                        many_count_flag += 1
                    if (value == 0 and value_other != 0) or (value != 0 and value_other == 0):
                        count_flag = value+value_other
                        arch_cross_map[point]       = count_flag
                        arch_cross_map[point_other] = count_flag
                    if value != 0 and value_other != 0:
                        continue
        
        
        result_json_array = []
        seen_svg_ids = set()
        
        for count_flag in range(1, many_count_flag):
            min_x = 999999
            min_y = 999999
            max_x = 0
            max_y = 0
            for point,value in arch_cross_map.items():
                if value == count_flag:
                    x,y = point
                    if min_x > x:
                        min_x = x
                    if min_y > y:
                        min_y = y
                    if max_x < x:
                        max_x = x
                    if max_y < y:
                        max_y = y
                        
                    # 查表组装 JSON
                    for meta in point_to_meta.get(point, []):
                        g_id = meta.get("g_id")
                        if g_id and g_id not in seen_svg_ids:
                            result_json_array.append(self.format_meta_to_json(meta, "xmlSvgParamsRule", "交叉点过多"))
                            seen_svg_ids.add(g_id)
                            
            if min_x == max_x:
                min_x -= 10
                max_x += 10
            if min_y == max_y:
                min_y -= 10
                max_y += 10
            min_x -= 5
            max_x += 5
            min_y -= 5
            max_y += 5
            left_top_point      = f"{min_x},{min_y}"
            left_bottom_point   = f"{min_x},{max_y}"
            right_top_point     = f"{max_x},{min_y}"
            right_bottom_point  = f"{max_x},{max_y}"
            points = f"{left_top_point} {left_bottom_point} {right_bottom_point} {right_top_point}"
            ET.SubElement(svg_data.root, "polygon", {
                "points": points,
                "stroke": "rgb(241,65,165)",
                "fill": "none"
            })
        new_file_name = f"{svg_data.dir_path}/check/{svg_data.base_name}_too_many_cross.svg"
        svg_data.tree.write(new_file_name)
        
        return result_json_array


    class SVGData:
        def __init__(self, file_name, file_path):
            self.file_name = file_name
            self.file_path = file_path
            self.base_name = file_name.split('.')[0]
            self.dir_path  = os.path.dirname(file_path)
            self.namespace = "http://www.w3.org/2000/svg"
            ET.register_namespace('', self.namespace)  # 设置默认命名空间，避免添加ns0
            self.tree = ET.parse(file_path)
            self.root = self.tree.getroot()
            
        def copy(self):
            # 注册命名空间
            ET.register_namespace('', self.namespace)  # 默认 SVG 命名空间
            ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
            ET.register_namespace('cge', 'http://iec.ch/TC57/2005/SVG-schema#')
            
            new_tree = copy.deepcopy(self.tree)
            new_svg_data = self.SVGData.__new__(self.SVGData)  # 不调用 __init__
            new_svg_data.file_name = self.file_name
            new_svg_data.file_path = self.file_path
            new_svg_data.base_name = self.base_name
            new_svg_data.dir_path  = self.dir_path
            new_svg_data.namespace = self.namespace
            new_svg_data.tree = new_tree
            new_svg_data.root = new_tree.getroot()
            return new_svg_data


    # ==========================================
    # 新增解析 XML 获取元数据的函数
    # ==========================================
    def load_xml_metadata(self, xml_path):
        """
        解析 CIM/XML 文件，返回以 ObjectID (rdf:ID) 为键的字典。
        支持所有设备类型 (Breaker, Circuit, ACLineSegment, Substation 等)
        """
        meta_dict = {}
        if not os.path.exists(xml_path):
            return meta_dict
        
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # 遍历 rdf:RDF 的所有直接子节点 (即所有的 CIM 设备)
            for elem in root:
                obj_id = None
                
                # 1. 寻找 rdf:ID 属性 (规避命名空间 URL)
                for k, v in elem.attrib.items():
                    if k.endswith('ID'): 
                        obj_id = v
                        break
                
                # 如果这个节点有 ID，就去它的子节点里找 PSRType
                if obj_id:
                    psr_type = ""
                    for child in elem:
                        # 2. 寻找带有 PSRType 的子标签
                        if child.tag.endswith('PSRType'):
                            # 3. 提取 rdf:resource 的值
                            for k, v in child.attrib.items():
                                if k.endswith('resource'):
                                    psr_type = v
                                    break
                            break # 找到了 PSRType 就不再遍历其他子节点了，提高效率
                    
                    # 存入字典，即使没有 PSRType (比如 Terminal)，也会存一个空字符串
                    meta_dict[obj_id] = {
                        "PSRType": psr_type
                    }
                    
        except Exception as e:
            logger.error(f"解析 XML 文件发生错误: {e}")
            
        return meta_dict


    def parse_acline(self, svg_data, list_all_points, all_segs, data_json, start_points, xml_metadata):
        # 找到 id 为 "ACLineSegmentClass" 的 <g> 元素
        acline_layer = svg_data.root.find(".//{http://www.w3.org/2000/svg}g[@id='ACLineSegmentClass']")
        
        if not acline_layer:
            return
        
        for g_element in acline_layer.findall('{http://www.w3.org/2000/svg}g'):
            # 提取当前 <g> 的 id (数字id)
            g_id = g_element.attrib.get('id', '')
            
            # 查找 metadata 里的 PSR_Ref 提取 ObjectName 和 ObjectID
            obj_name = ""
            obj_id = ""
            for elem in g_element.iter():
                tag = elem.tag.split('}')[-1]
                if tag == 'PSR_Ref':
                    obj_name = elem.attrib.get('ObjectName', '')
                    obj_id = elem.attrib.get('ObjectID', '')
                    break
                    
            # 去 XML 字典里查找对应的 PSRType
            extra_info = xml_metadata.get(obj_id, {})
            
            # 打包业务元数据
            meta_data = {
                "g_id": g_id,
                "ObjectName": obj_name,
                "ObjectID": obj_id,
                "PSRType": extra_info.get("PSRType", "")
            }

            for child in g_element:
                points = child.attrib.get('points')
                origin_d = child.attrib.get('d')
                stroke_dasharray = child.attrib.get('stroke-dasharray') 
                
                if not stroke_dasharray:
                    # 暂时只判断虚线的相交
                    continue
                    
                if points:
                    seg = self.parse_points(points)
                    if not seg:
                        continue
                    seg_len = len(seg)
                    
                    xy,x2y2 = seg[0]
                    start_points.append(xy)
                    xy,x2y2 = seg[seg_len-1]
                    start_points.append(x2y2)
                    
                    # 【修改点】：将 points 和 meta_data 组装成字典存入数组
                    wrapper = {"meta": meta_data, "segments": seg}
                    all_segs.append(wrapper)  
                    list_all_points.append(wrapper)  
                    continue
                    
                if origin_d:
                    replace_pattern = r"A[\d\.]+,[\d\.]+\s+\d+\s+\d+\s+\d+\s+[\d\.]+,[\d\.]+"
                    segment_dict = {
                        "meta": meta_data, # 加入业务属性
                        "d": {
                            "value": []
                        },
                        "arch": {
                            "value": []
                        }
                    }
                    list_d = []
                    list_change_d = []
                    # 判断d是否有圆弧
                    if re.search(replace_pattern, origin_d):
                        # 把d中的圆弧去掉
                        change_d = re.sub(replace_pattern, '', origin_d)
                        
                        seg = self.parse_path(change_d)
                        if not seg:
                            continue
                        seg_len = len(seg)
                        
                        xy,x2y2 = seg[0]
                        start_points.append(xy)
                        xy,x2y2 = seg[seg_len-1]
                        start_points.append(x2y2)
                        
                        # 【修改点】：存入包装好的数据
                        all_segs.append({"meta": meta_data, "segments": seg})  
                        
                        list_change_d.append(seg)  
                        list_d.append(list_change_d)
                        seg_first = list_change_d[0]
                        for i in range(len(seg_first)):
                            x,y = seg_first[i]
                            list_tmp = [x, y]
                            segment_dict["d"]["value"].append(list_tmp)
                            
                        # 正则表达式匹配 A 命令及其前后的坐标
                        arch_pattern = r"M(\d+\.\d+),(\d+\.\d+)\s+A\d+\.\d+,\d+\.\d+\s+\d+\s+\d+\s+\d+\s+(\d+\.\d+),(\d+\.\d+)"
                        arch_matches = re.findall(arch_pattern, origin_d)
                        for arch_match in arch_matches:
                            start_x, start_y, end_x, end_y = arch_match
                            list_1 = [float(start_x), float(start_y)]
                            list_2 = [float(end_x), float(end_y)]
                            list_tmp = [list_1, list_2]
                            segment_dict["arch"]["value"].append(list_tmp)
                        
                        data_json.append(segment_dict)
                        
                    else:
                        # 不存在圆弧，解析d，打包存入
                        all_segs.append({
                            "meta": meta_data, 
                            "segments": self.parse_path(origin_d)
                        })  
                    continue
                    

    def handle_one(self, task_type, svg_path, xml_path) -> list:
        # 判断svg_path或xml_path是否存在
        if not os.path.exists(svg_path) or not os.path.exists(xml_path):
            return {
                    "success": False,
                    "result": [],
                    "error_message": "SVG或XML文件路径不存在"
                }
            
        # 提前解析 XML 数据
        xml_metadata = self.load_xml_metadata(xml_path)
            
        file_name = os.path.basename(svg_path)
        svg_data = self.SVGData(file_name, svg_path)
        
        list_all_points = []    # 所有的points的集合 (包装后)
        all_segs        = []    # 所有的d 和 points的集合 (包装后)
        data_json       = []    # 构造json数据
        start_points    = []    # 所有的起始点的集合
        
        # 传入 xml_metadata
        self.parse_acline(self, svg_data, list_all_points, all_segs, data_json, start_points, xml_metadata)
        
        # 【新增映射字典】：用于记录 (x,y) 坐标对应的所有 meta 数据
        point_to_meta = {}
        
        def add_meta_to_point(pt, meta1, meta2=None):
            """将产生交点的业务数据绑定到交叉点坐标上"""
            if pt not in point_to_meta:
                point_to_meta[pt] = []
            existing_ids = [m.get('g_id') for m in point_to_meta[pt]]
            
            if meta1 and meta1.get('g_id') not in existing_ids:
                point_to_meta[pt].append(meta1)
                existing_ids.append(meta1.get('g_id'))
            if meta2 and meta2.get('g_id') not in existing_ids:
                point_to_meta[pt].append(meta2)

        # json_string = json.dumps(data_json, indent=4)
        
        arch_cross = []
        self_cross = []
        data_json_other = data_json
        #判断圆弧的交点
        for i, item in enumerate(data_json):
            meta_current = item["meta"] # 取出当前圆弧的 meta
            if len(item['arch']['value']) == 0:
                continue
            
            for j in range(len(item['arch']['value'])):
                arch = item['arch']['value'][j]
                cross_flag = False
                
                for i_other, item_other in enumerate(data_json_other):
                    meta_other = item_other["meta"]
                    check_flag = True
                    if len(item_other['arch']['value']) == 0:
                        continue
                    else:
                        for k in range(len(item_other['arch']['value'])):
                            arch_other = item_other['arch']['value'][k]
                            if arch == arch_other:
                                check_flag = False
                                break
                    if check_flag == True:
                        for p in range(len(item_other['d']['value'])):
                            each_d = item_other['d']['value'][p]
                            inter = self.line_intersection(arch, each_d)
                            if inter:
                                cross_flag = True
                                arch_cross.append(inter)
                                add_meta_to_point(inter, meta_current, meta_other) # 记录映射
                                
                # 循环 list_all_points 需要加上 ["segments"]
                for u in range(len(list_all_points)):
                    meta_other_pt = list_all_points[u]["meta"]
                    for each_points in list_all_points[u]["segments"]:
                        inter = self.line_intersection(arch, each_points)
                        if inter:
                            cross_flag = True
                            arch_cross.append(inter)
                            add_meta_to_point(inter, meta_current, meta_other_pt) # 记录映射
                            
                if cross_flag == False:
                    # 【修改点】：自交叉无法通过交点查表，将对象元数据一同装入
                    self_cross.append((arch, meta_current)) 
        
        # 检查所有d和points的相交
        all_cross = []
        for i in range(len(all_segs)):
            meta_i = all_segs[i]["meta"]
            for seg1 in all_segs[i]["segments"]:
                for j in range(i+1, len(all_segs)):
                    meta_j = all_segs[j]["meta"]
                    for seg2 in all_segs[j]["segments"]:
                        inter = self.line_intersection(seg1, seg2)
                        if inter and inter not in start_points:
                            all_cross.append(inter)
                            add_meta_to_point(inter, meta_i, meta_j) # 记录映射
        
        os.makedirs(svg_data.dir_path+"/check", exist_ok=True)
        svg_data_copy = svg_data.copy()
        
        # 分发任务并传入映射字典，直接返回 JSON 数组 (list)
        if task_type == "no_cross":
            return self.handle_no_cross(svg_data_copy, all_cross, arch_cross, point_to_meta)

        # 处理自交叉点
        if task_type == "self_cross":
            return self.handle_self_cross(svg_data_copy, self_cross)

        # 处理交叉点过多
        if task_type == "too_many_cross":
            return self.handle_too_many_cross(svg_data_copy, arch_cross, point_to_meta)

        return []

    def process(self, task_type, svg_path:str, xml_path:str) -> list:
        """直接返回 JSON 对象数组供外部 (如 FastAPI) 序列化调用"""
        result = self.handle_one(task_type, svg_path, xml_path)
        return result