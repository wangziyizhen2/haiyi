import os
import subprocess
import logging
import sys
import traceback
import json
import time


def GetResults():
    ocr_json = "kongzhi_YellowOnly_result.json"
    with open(ocr_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = data["rec_texts"]
    scores = data["rec_scores"]
    polys = data["rec_polys"]

    data_map = {}
    count = 0

    # ========= 1. 构建 data_map =========
    for text in texts:
        data_map[count] = []

        single_text = text
        single_score = scores[count]
        array_poly = polys[count]

        xs = [p[0] for p in array_poly]
        ys = [p[1] for p in array_poly]
        average_x = sum(xs) / 4
        average_y = sum(ys) / 4

        data_map[count].append(single_text)              # 0: 文本
        data_map[count].append([average_x, average_y])   # 1: 中心点
        data_map[count].append(single_score)             # 2: 置信度
        if single_score < 0.9:
            data_map[count].append(1)  # 3: 不处理
            print(f"Low score skip: {single_text} ({single_score})")
        else:
            data_map[count].append(0)  # 待处理
        count += 1

    all_results = []

    # ========= 2. 做 X 对齐 + Y 连通聚类 =========
    for key, value in data_map.items():
        need_handle = value[3]
        if need_handle == 1:
            continue

        text = value[0]
        poly = value[1]
        x = poly[0]
        y = poly[1]

        result_array = [text]
        y_array = [y]

        for key2, value2 in data_map.items():
            if value2[3] == 1:
                continue

            text2 = value2[0]
            if text2 == text:
                continue

            poly2 = value2[1]
            x2 = poly2[0]
            y2 = poly2[1]

            x_diff = abs(x - x2)
            is_join = 0
            print("")
            print("")
            print("")
            print(f"gjs  --> text is {text} and x is {x} and y is {y}")
            print(f"gjs  --> text2 is {text2} and x2 is {x2} and y2 is {y2}")
            print(f"gjs  --> x_diff is {x_diff}")
            
            if x_diff < 110: #xx是预估数值,或许会调整
                for each_y in y_array:
                    y_diff = abs(each_y - y2)
                    print(f"gjs  --> y_diff is {y_diff}")
                    if y_diff < 100:
                        print(f"gjs  --> y_diff less than 100")
                        is_join = 1
                        break

            if is_join == 1:
                print(f"gjs  --> is_join is 1 and text2 is {text2}")
                y_array.append(y2)
                result_array.append(text2)
                value2[3] = 1  # 标记为已处理
            print("")
            print("")
            print("")

        value[3] = 1

        # 多行结果用 \n 拼接
        merged = "\n".join(result_array)
        all_results.append(merged)

    final_result = \
    {
            "success": True,
            #"image": img_path,
            "result": all_results,
            "error_message": ""
    }

    #final_result = \
    #{
    #    image_name: 
    #    {
    #        "success": True,
    #        #"image": img_path,
    #        "result": all_results,
    #        "error_message": ""
    #    }
    #}
    
    #_save_result_json(img_root, final_result)
    print(f"gjs test --> final_result is {final_result}")

    return final_result



def main():
    GetResults()
    

if __name__ == "__main__":
    main()