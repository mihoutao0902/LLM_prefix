import pandas as pd
import requests
import json
import logging
from datetime import datetime
import os

def setup_logger():
    """配置日志记录器，同时输出到控制台和文件"""
    
    # 创建一个与脚本同名的日志文件夹
    log_dir = 'logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 使用时间戳创建唯一的日志文件名
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = os.path.join(log_dir, f'test_run_{timestamp}.log')

    # 获取根日志记录器
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 如果已经有处理器，先移除，防止重复添加
    if logger.hasHandlers():
        logger.handlers.clear()

    # 创建文件处理器
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 创建控制台处理器
    stream_handler = logging.StreamHandler()
    stream_formatter = logging.Formatter('%(message)s') # 控制台输出可以简洁一些
    stream_handler.setFormatter(stream_formatter)
    logger.addHandler(stream_handler)

    return logger

def process_request(logger, url, payload):
    """
    发送单个请求，处理完整的SSE流，并返回最终的参数状态。
    
    :param logger: 日志记录器实例
    :param url: 请求的URL
    :param payload: 发送的JSON数据
    :return: 从流中获取的最后一个 'parameter' 字典，如果失败则返回 None
    """
    logger.info("="*50)
    logger.info(f"发送请求到: {url}")
    # 使用json.dumps美化输出，方便阅读
    logger.info(f"Payload:\n{json.dumps(payload, indent=2, ensure_ascii=False)}")
    logger.info("-" * 50)
    
    latest_parameter = None
    
    try:
        response = requests.post(url, json=payload, stream=True, timeout=20)
        # 检查HTTP状态码
        response.raise_for_status()
        
        logger.info("开始接收SSE流式响应:")
        
        # 逐行处理响应
        for line in response.iter_lines():
            if not line:
                continue

            decoded_line = line.decode('utf-8')
            
            # 如果是 SSE data 行，尝试解析和美化
            if decoded_line.startswith('data:'):
                json_data_str = decoded_line[5:].strip()
                try:
                    # 解析JSON数据
                    event_data = json.loads(json_data_str)
                    
                    # 使用 json.dumps 美化 JSON 字符串并记录
                    # 将美化后的JSON字符串重新拼接为 logger.info 的输出
                    pretty_json = json.dumps(event_data, indent=2, ensure_ascii=False)
                    logger.info(f"  [PARSED & PRETTY] {pretty_json}")

                    # 检查并更新最新的parameter状态
                    if 'data' in event_data and 'parameter' in event_data['data']:
                        latest_parameter = event_data['data']['parameter']
                        logger.info(f"    [PARAM] 更新参数状态")

                    # 检查流是否结束
                    if event_data.get('done') is True:
                        logger.info("检测到 'done: True'，此轮响应结束。")
                        break # 退出循环，因为流已结束

                except json.JSONDecodeError:
                    logger.error(f"JSON解析失败: {json_data_str}")
                    # 如果解析失败，仍然记录原始行
                    logger.info(f"  [RAW] {decoded_line}")
                    continue
            else:
                # 非 data 行，直接记录
                logger.info(f"  [RAW] {decoded_line}")
                    
    except requests.exceptions.RequestException as e:
        logger.error(f"请求失败: {e}")
        return None
    except Exception as e:
        logger.error(f"处理响应时发生未知错误: {e}")
        return None

    logger.info("="*50 + "\n")
    return latest_parameter


def main():
    """主执行函数"""
    logger = setup_logger()
    
    try:
        # 读取Excel文件
        # df = pd.read_excel('multi_follow_test.xlsx')
        df=pd.read_excel(r"D:\wuxian\test_multi_task\multi_follow_test2.xlsx")
        # df=pd.read_excel('D:\wuxian\test_multi_task\multi_follow_test.xlsx')
        logger.info(f"成功加载 'multi_follow_test.xlsx'，共 {len(df)} 条测试用例。")
    except FileNotFoundError:
        logger.error("'multi_follow_test.xlsx' 文件未找到，请确保文件在脚本同一目录下。")
        return

    url = "http://192.168.1.102:45675/user-intent/unified-stream"

    # 遍历DataFrame的每一行
    for index, row in df.iterrows():
        case_num = index + 1
        logger.info(f"\n{'#'*20} 开始执行测试用例 {case_num} {'#'*20}")

        try:
            # --- 1. 初始请求 ---
            initial_query = row['user_input']
            if pd.isna(initial_query):
                logger.warning(f"用例 {case_num} 的 'user_input' 为空，跳过。")
                continue
            
            payload = {"user_input": initial_query}

            current_params = process_request(logger, url, payload)

            # --- 2. 第一次追问 ---
            follow_up_1 = row['follow_up_1']
            # 获取子任务个数
            sub_task_count = len(current_params["sub_tasks"])
            print(f"子任务个数: {sub_task_count}")
            # last_success_1="true"
            success_array = [False for i in range(sub_task_count)]
            print(success_array)
            if pd.notna(follow_up_1):
                if current_params:
                    # payload = {"user_input": follow_up_1, "prev_parameter": current_params}
                    payload = {"user_input": follow_up_1, "prev_parameter": current_params,"last_success":success_array}
                    current_params = process_request(logger, url, payload)
                else:
                    logger.warning(f"用例 {case_num}: 因上一步未获取到参数，跳过第一次追问。")

            # --- 3. 第二次追问 ---
            follow_up_2 = row['follow_up_2']
            # 获取子任务个数
            sub_task_count = len(current_params["sub_tasks"])
            print(f"子任务个数: {sub_task_count}")
            success_array = [True if i == 0 else False for i in range(sub_task_count)]
            print(success_array)
            if pd.notna(follow_up_2):
                if current_params:
                    payload = {"user_input": follow_up_2, "prev_parameter": current_params,"last_success":success_array}
                    # 最后的请求，我们仍然处理它以记录日志
                    process_request(logger, url, payload)
                else:
                    logger.warning(f"用例 {case_num}: 因上一步未获取到参数，跳过第二次追问。")

        except Exception as e:
            logger.error(f"处理测试用例 {case_num} 时发生严重错误: {e}", exc_info=True)
            # 即使出错，也继续下一个用例
            continue
            
    logger.info("所有测试用例执行完毕。")




if __name__ == "__main__":
    main()
