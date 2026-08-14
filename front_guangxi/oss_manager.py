import oss2
from config_manager import config_manager

class OssManager:
    def __init__(self):
        # 1. 配置和连接
        config = {
            "accessKeyId": config_manager.accessKeyId,
            "accessKeySecret": config_manager.accessKeySecret,
            "endpoint": config_manager.endpoint,
            "bucketName": config_manager.bucketName
        }

        self.auth = oss2.Auth(config["accessKeyId"], config["accessKeySecret"])
        self.bucket = oss2.Bucket(self.auth, config["endpoint"], config["bucketName"])

        # 2. 指定你想访问的文件的完整 Key
        object_key = "DevicePic/0406/l123456789aaaa/d123456789aaaa.zip"  # 请替换为实际的文件名

        # 3. 指定下载到本地的保存路径和文件名
        local_dir = "./"
        file_name = object_key.split('/')[-1]
        local_file_path = os.path.join(local_dir, file_name)

        try:
            print(f"正在下载文件 {object_key} ...")
            # 下载文件到本地
            bucket.get_object_to_file(object_key, local_file_path)
            print(f"下载成功！已保存到：{local_file_path}")

        except NoSuchKey as e:
            print(f"文件不存在: 请检查 Key 是否拼写正确，错误信息: {e}")
        except Exception as e:
            print(f"发生错误: {e}")

oss_manager = OssManager()