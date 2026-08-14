import uuid
import logging
import time
import json
import requests
import zipfile
import os
import shutil
from collections import Counter
from db_manager import db_manager
from db_manager import ocsdb_manager
from itertools import groupby
from oss_manager import oss_manager
from config_manager import config_manager

logger = logging.getLogger("task")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

#value 第一个参数 0单张图片，1批量图片
#value 第二个参数 设备类型
#value 第三个参数 需要校验的参数
#要求前端传入的参数必须包含设备类型
RULESMAP = {
    "变压器设备台账名称与现场标识牌名称不符": [0,"变压器", "名称"],
    "开关设备台账名称与现场标识牌名称不符": [0,"开关", "名称"],
    "现场同一条线路下的杆塔编号标识牌重复": [1,"杆塔", "编号"],
    "变压器额定容量错误": [0,"变压器", "额定容量"],
    "开关额定电流错误": [0,"开关", "额定电流"],
    "开关开断容量错误": [0,"开关", "开断容量"],
    "变压器缺少用户编号":[0,"变压器","编号"],
    "变压器额定电流校验":[0,"变压器","额定电流"],
    "变压器额定电压校验":[0,"变压器","额定电压"],
    "变压器额定频率校验":[0,"变压器","额定频率"],
    "变压器冷却方式校验":[0,"变压器","冷却方式"],
    "杆塔编号重复":     [1,"杆塔", "编号"]
}


class RuleTask:
    def __init__(self, rule_data):
        """
        初始化任务的初始参数。一个 HTTP 请求可以生成多个此类对象。
        """
        self.task_id = str(uuid.uuid4())
        self.ryld = rule_data.get("ryld", "")
        self.dwbm = rule_data.get("dwbm", "")
        self.start_time = rule_data.get("start_time", "")
        self.end_time   = rule_data.get("end_time", "")
        self.ywhcType0 = rule_data.get("ywhcType0", "")
        self.ywhcType1 = rule_data.get("ywhcType1", "")
        self.ywhcType2 = rule_data.get("ywhcType2", "")
        self.tmjhGzbh  = rule_data.get("tmjhGzbh", "")
        self.tmjhGzmc  = rule_data.get("tmjhGzmc", "")
        self.tmjhGzsm  = rule_data.get("tmjhGzsm", "")
        
        #self.dwbm = dwbm
        #self.start_time = start_time
        #self.end_time = end_time
        #self.tmjhGzmc = tmjhGzmc
        self.line_data = {}     #馈线合集
        self.device_data = {} #设备合集
        self.result_list = []

    def get_line_data(self):
        #从数据库中获取馈线数据
        sql = " SELECT * FROM sbzx_pic WHERE dwbm = %s AND update_time > %s AND update_time < %s AND is_pic_exist=1  ORDER BY line_id ASC "
        #参数变成了一个元组，严格按照 %s 出现的顺序对应
        params = (self.dwbm, self.start_time, self.end_time)
        #调用查询
        try:
            results = db_manager.fetch_all(sql, params)
            #使用 groupby 进行分组，key 指定为字典中的 'line_id'
            for line_id, group in groupby(results, key=lambda x: x['line_id']):
                #group 是一个迭代器，将其转换为列表，里面包含了当前 line_id 的所有行数据
                group_rows = list(group)
                self.line_data[line_id] = []
                for row in group_rows:
                    #id line_id update_time task_status dwbm
                    line_id   = row['line_id']
                    line_name = row['line_name']
                    device_id = row['id']
                    classify_name = row['classify_name']
                    path = f"{self.dwbm}/{line_id}/{device_id}.zip"
                    #获得不同馈线的设备id，放到组合里，key是馈线id
                    self.line_data[line_id].append({
                        "device_id": device_id,
                        "classify_name": classify_name,
                        "line_id": line_id,
                        "line_name" : line_name,
                        "path": path
                    })
            return True
        except Exception:
            logger.error("sql execute failed")
            return False

    def get_picture(self):
        for line_id, devices in self.line_data.items():
            #line_id 馈线id
            #devices 各个设备
            for device in devices:
                path = device.path
                line_dir = os.path.join(CURRENT_DIR, "picture", self.dwbm, line_id)
                os.makedirs(line_dir, exist_ok=True)
                file_name = path.split('/')[-1]
                local_file_path = os.path.join(line_dir, file_name)
                try:
                    logger.info(f"oss downloading file:{path} ")
                    oss_manager.bucket.get_object_to_file(path, local_file_path)
                    logger.info(f"oss download file {path} success")
                except Exception as e:
                    logger.error(f"oss download file error: {e}")

                extract_dir = os.path.splitext(path)[0]
                os.makedirs(extract_dir, exist_ok=True)
                try:
                    with zipfile.ZipFile(path, 'r') as zip_ref:
                        zip_ref.extractall(extract_dir)
                        device['path'] = extract_dir
                except Exception as e:
                    logger.error(f"file:{zip_path} unzip failed...")

                #获取设备id
                #device_id = device['device_id']
                #根据设备id去获取图片，todo，这里可能出现的问题是，多个任务，可能会多次获取同一张图片。这个问题暂时不处理，就多次获取
                #搞个假的，去服务器用cp获取图片，todo，放到不同目录，用task_id去区分
                #src_file = f"/data/gjs/test_then_del/images/{device_id}.jpg"  # 假设图片在这个路径
                #line_id_dir = f"/data/gjs/test_then_del/images2/{line_id}"
                #os.makedirs(line_id_dir, exist_ok=True)
                #dst_file = f"{line_id_dir}/{device_id}.jpg"
                #shutil.copy2(src_file, dst_file)
                #device['path'] = dst_file  # 更新设备字典中的路径

            #一条馈线处理完成
    
    def ocr_process(self, task_type, file_path):
        #调用图像识别程序
        url = f"http://{config_manager.ocr_ip}:{config_manager.ocr_port}"
        # 准备表单数据
        data = {
            "task_type": {task_type}
        }
        # 准备文件（对应 -F "file=@..."）
        files = {
            "file": open(file_path, "rb")
        }
        try:
            # 发送 POST 请求
            response = requests.post(url, data=data, files=files, timeout=240)
            logger.info(f"ocr process response is {response}")
            try:
                result_json = response.json()
                logger.info(f"ocr process result_json is {result_json}")
            except json.JSONDecodeError as e:
                logger.error("ocr result json parse failed")
                return False
            return True, result_json
            
        except Exception as e:
            logger.error(f"ocr process failed, and error is {e}")
            return False
        finally:
            # 关闭文件
            files["file"].close()

    def send_message(self, json_data):
        url = f"http://{config_manager.web_ip}:{config_manager.web_port}"
        response = requests.post(url, json=json_data)
        #todo 是否需要处理回复的message

    def single_check(self, rule_map, line_id, line_name, devices):
        #单张图片校验
        rule_devicetype = rule_map[1] if rule_map else None
        rule_paramtype  = rule_map[2] if rule_map else None
        for device in devices:
            device_id = device['device_id']
            device_type = device['classify_name']
            #判断图片设备类型与规则设备类型是否一致
            if device_type != rule_devicetype:
                logger.info(f"line:{line_id} device ID:{device_id} device type:{device_type}  with rule device type:{rule_devicetype} not same, continue")
                continue
            #可能存在一种情况，前端传入的内容确实没有设备类型，或者泛设备类型，有这种需求再考虑处理
            
            img_dir = device['path']
            for item in os.listdir(img_dir):
                img_path = os.path.join(img_dir, item)
                if os.path.isfile(img_path):
                    success, response = self.ocr_process(device_type, img_path)
                    if success == False:
                        continue
                        #json_data = {
                        #    "line_id":line_id,
                        #    "results":[],
                        #    "error":"ocr process failed"
                        #}
                        #self.send_message(json_data)

            device_name = os.path.basename(img_path)
            if device_name not in response:
                logger.error("single check device name not in ocr response")
                continue
            try:
                parameters = response[device_name]['result']['parameters']
            except (KeyError, TypeError) as e:
                logger.error(f"single check get parameters failed: {e}")
                continue
            clean_parameters = {} #构造无空格的key-value对，存入对象中
            for key, value in parameters.items():
                clean_key = key.replace(' ', '')
                clean_value = value.replace(' ', '')
                clean_parameters[clean_key] = clean_value
            self.device_data[device_id] = clean_parameters
            
            device_sql = """
            SELECT 
                t.tech_name,
                t.tech_value,
                t.units
            FROM 
                sbzx_tech_param_data t
            INNER JOIN 
                sbzx_base_info_data b ON t.wid = b.id
            WHERE 
                b.bureau_code = %s
                AND b.id = %s
                AND b.classify_name LIKE %s;
            """
            #todo 需要处理结果中的中文吗 比如三相->3相
            device_params = (self.dwbm, device_id, f'%{device_type}%')

            device_results = ocsdb_manager.fetch_all(device_sql, device_params)

            for row in device_results:
                #得到结果，保存起来，后面的规则可能用到
                tech_name =  row['tech_name']
                tech_value = row['tech_value']
                units = row.get('units') or ""
                #对比结果
                if rule_paramtype in tech_name:
                    #判断值
                    ocs_value = f"{tech_value}{units}"
                    try:
                        ocr_value = self.device_data[device_id][tech_name]
                    except KeyError:
                        ocr_value = ""
                    if ocs_value == ocr_value:
                        #校验通过
                        pass
                    else:
                        #校验不通过，构造json
                        self.result_list.append({
                            "device_id":device_id,
                            "message":self.tmjhGzmc
                            })
                        logger.info(f"single check not pass, ocr:{ocr_value}, sql:{ocs_value}")
                        json_data = {
                            "dwbm":self.dwbm,
                            "ryld":self.ryld,
                            "ywhcType0":self.ywhcType0,
                            "ywhcType1":self.ywhcType1,
                            "ywhcType2":self.ywhcType2,
                            "tmjhGzbh":self.tmjhGzbh,
                            "tmjhGzmc":self.tmjhGzmc,
                            "tmjhYcsm":"台账:{ocs_value}, 图像:{ocr_value}, 校验不通过",
                            "kxGisid":line_id,
                            "kxMc":line_name,
                            "sbGisid":device_id,
                            "sbmc":"",
                            "sbFl":device_type
                        }

        return
        #一条馈线所有图片处理完毕
        '''
        json_data = {
            "line_id":line_id,
            "results":[]
            "dwbm":self.dwbm,
            "ryld":self.ryld,
            "ywhcType0":self.ywhcType0,
            "ywhcType1":self.ywhcType1,
            "ywhcType2":self.ywhcType2,
            "tmjhGzbh":self.tmjhGzbh,
            "tmjhGzmc":self.tmjhGzmc,
            "tmjhYcsm":
            "kxGisid":line_id,
            "kxMc":,
            "sbGisid":device_id,
            "sbmc":,
            "sbFl":
        }
        '''
        for result in self.result_list:
            device_id1 = result["device_id"]
            message = result["message"]
            json_data["results"].append({device_id1:{"message":message}})
        logger.info(json.dumps(json_data, ensure_ascii=False, indent=2))
        
        self.send_message(json_data)
        self.result_list = []

    def multi_check(self, rule_map, line_id, line_name, devices):
        #批量，不需要打包图片，单张图片进行识别，最后由当前程序进行处理
        rule_devicetype = rule_map[1] if rule_map else None
        rule_paramtype = rule_map[2] if rule_map else None

        for device in devices:
            device_id = device['device_id']
            device_type = device['classify_name']

            if device_type != rule_devicetype:
                continue
            
            img_name = f"{device_id}.jpg"
            img_path = f"/data/gjs/test_then_del/images2/{line_id}/{img_name}"
            
            #调用图像识别程序
            task_type = f"{rule_devicetype}{rule_paramtype}"
            success,response = self.ocr_process(task_type, img_path)
            logger.info(f"gjs test --> multi check ocr process success is {success}")
            if success == False:
                continue

            result = response[img_name]['result']
            if result:
                self.result_list.append(result)
            else:
                logger.info(f"multi check {img_name} no result or result is null")
            

        if len(self.result_list) <= 1:
            #不再处理，这一步理应放在图像识别的前面进行处理。考虑到devices中的设备类型无法再次进行拆分，暂时放到后面判断
            logger.info("multi check result_list <=1, return")
            return
        #所有图片识别完成 结果处理
        #批量数据暂时不需要和台账数据进行比较
        
        text_list = []
        dup_list = []
        for item in self.result_list:
            #比较相同部分
            if rule_devicetype == "杆塔" and rule_paramtype == "编号":
                pole_sn = item[0].get('pole_sn', "")
                pole_sn = pole_sn.replace(" ", "")
                text_list.append(pole_sn)
            if rule_devicetype == "开关" and rule_paramtype == "编号":
                device_sn = item[0].get('device_sn', "")
                device_sn = device_sn.replace(" ", "")
                text_list.append(device_sn)
            #todo

        counter = Counter(text_list)
        dup_list = [item for item,count in counter.items() if count > 1]

        json_data = {
            "line_id":line_id,
            "results":dup_list
        }
        logger.info(json.dumps(json_data, ensure_ascii=False, indent=2))

        self.send_message(json_data)
        self.result_list = []

    def check(self):
        for line_id, devices in self.line_data.items():
            logger.info(f"start line {line_id} check")
            line_name = devices[0]['line_name'] if devices else ""
            #判断规则，如果规则是一批图片，则打包图片
            rule_map = RULESMAP.get(self.tmjhGzmc, None)
            rule_batch = rule_map[0] if rule_map else None  #规则是单张图片还是一批图片识别
            #rule_devicetype = rule_map[1] if rule_map else None
            #rule_paramtype = rule_map[2] if rule_map else None
            if not rule_map:
                logger.error(f"rule_map is null, maybe tmjhGzmc not exist,and tmjhGzmc is {self.tmjhGzmc}")
                continue
            if not line_id:
                logger.error(f"line_id is null, continue")
                continue
            if rule_batch == 0:
                self.single_check(rule_map, line_id, line_name, devices)
            elif rule_batch == 1:
                self.multi_check(rule_map, line_id, line_name, devices)
            else:
                logger.info(f"unknown rule type: {self.tmjhGzmc}")
                continue
    
    def clean(self):
        picture_dir = os.path.join(CURRENT_DIR, "picture")
        if os.path.exists(picture_dir):
            shutil.rmtree(picture_dir)
        else:
            logger.info(f"clean dir not exist: {picture_dir}")

    def execute(self):
        """
        真正的耗时业务逻辑在这个方法里执行。
        由于它将被放入线程池运行，这里面可以使用同步/阻塞的方法（例如OpenCV,OCR推理等）。
        """
        logger.info(f"start execute task:{self.task_id} rule:{self.tmjhGzmc}")
        self.status = "processing"
        try:
            #获取数据库中每一条馈线数据
            self.get_line_data()

            #获取图片
            self.get_picture()

            #校验流程
            self.check()

            logger.info(f"task:{self.task_id} execute success, rule:{self.tmjhGzmc}")
            self.status = "completed"
            
        except Exception as e:
            logger.error(f"task:{self.task_id} execute failed:{e}", exc_info=True)
            self.status = "failed"
            #根据需要决定是否向上抛出异常
        finally:
            #删除所有中间数据
            self.clean()