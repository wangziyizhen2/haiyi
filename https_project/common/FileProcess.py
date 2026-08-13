import os
import zipfile

# 递归收集图片
def collect_images(base_dir: str):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    images = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith(exts):
                images.append(os.path.join(root, f))
    return images

#压缩包解压
def safe_extract_zip(zip_path: str, extract_to: str):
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