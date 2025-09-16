import requests
import yaml
import json
import logging
import re
from typing import List, Dict, Any, Optional, Tuple, Generator
import datetime
import time
import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- 日志配置 ---
logger = logging.getLogger()
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    log_filename = datetime.datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S.log")
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

# --- 辅助函数 ---
# FIX START: 移除了将\n文本转换为数组的逻辑
def format_body_for_log(body: Any) -> str:
    """
    将请求体格式化为适合日志输出的字符串。
    """
    if not isinstance(body, (dict, list)):
        return str(body)
    try:
        # 直接将字典或列表转换为格式化的JSON字符串，保留原始字符串中的\n
        return json.dumps(body, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"格式化日志内容时出错: {e}")
        return str(body)
# FIX END

def _clean_llm_response_for_history(content: str) -> str:
    """ 从LLM的响应中移除<intent>及其之后的所有内容，用于构建纯净的对话历史。 """
    if not isinstance(content, str):
        return ""
    first_tag_pos = content.find('<intent>')
    if first_tag_pos != -1:
        return content[:first_tag_pos].strip()
    return content.strip()

# --- 对话状态管理器 ---
class ConversationStateManager:
    """
    管理对话状态。
    - 状态生命周期: 'active' -> 'completed' (缓冲期) -> 'cleaned'
    - 增加 'last_interacted_turn' 字段用于超时判断。
    - 任务在JSON中只标记状态，永不删除。
    """
    def __init__(self, state_file: str, config: Dict[str, Any]):
        self.state_file = state_file
        self.task_timeout_rounds = config.get('client', {}).get('task_timeout_rounds', 3)
        logger.info(f"对话状态管理器已初始化，使用状态文件: {self.state_file}，任务超时设置为 {self.task_timeout_rounds} 轮。")
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    logger.info(f"从 {self.state_file} 加载现有状态。")
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.error(f"加载状态文件 {self.state_file} 失败: {e}。将创建新状态。")
        return self._get_initial_state()

    def _save_state(self):
        try:
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(self.state, f, ensure_ascii=False, indent=2)
            logger.debug(f"状态已保存到 {self.state_file}")
        except IOError as e:
            logger.error(f"保存状态到 {self.state_file} 失败: {e}")

    def _get_initial_state(self) -> Dict[str, Any]:
        return {
            "llm_messages": [],
            "intent_parameter": None,
            "user_input_history": [],
            "turn_count": 0
        }

    def reset(self):
        logger.info("--- 重置对话状态 ---")
        self.state = self._get_initial_state()
        self._save_state()

    def get_full_state(self) -> Dict[str, Any]:
        return self.state

    def clean_lapsed_tasks(self, follow_up_to_completed_index: Optional[int] = None):
        """将上一轮完成且本轮无追问的任务标记为 'cleaned'"""
        if not self.state.get("intent_parameter"):
            self.state['turn_count'] = self.state.get('turn_count', 0) + 1
            return

        self.state['turn_count'] = self.state.get('turn_count', 0) + 1
        
        for i, task in enumerate(self.state["intent_parameter"].get("sub_tasks", [])):
            if task.get("status", "active") == 'active':
                last_interacted = task.get('last_interacted_turn', self.state['turn_count'])
                if (self.state['turn_count'] - last_interacted) >= self.task_timeout_rounds:
                    task['status'] = 'completed'
                    print(f"状态更新: 任务 {i} ('{task.get('sub_task')}') 因超时已完成。")
                    logger.info(f"任务 {i} ('{task.get('sub_task')}') 因超时被强制标记为 'completed'。")

        for i, task in enumerate(self.state["intent_parameter"].get("sub_tasks", [])):
            if task.get("status") == 'completed':
                if i != follow_up_to_completed_index:
                    task['status'] = 'cleaned'
                    print(f"状态更新: 任务 {i} ('{task.get('sub_task')}') 已清理。")
                    logger.info(f"任务 {i} ('{task.get('sub_task')}') 已过缓冲期，状态更新为 'cleaned'。")
        self._save_state()

    def save_final_state(self, user_input: str, llm_response: str, 
                         final_master_parameter: Optional[Dict[str, Any]]):
        self.state["llm_messages"].append({"role": "user", "content": user_input})
        self.state["llm_messages"].append({"role": "assistant", "content": llm_response})
        self.state["user_input_history"].append(user_input)
        self.state["intent_parameter"] = final_master_parameter
        self._save_state()

    def signal_task_completion(self, chosen_task_index: int):
        if not self.state.get("intent_parameter"): return
        
        sub_tasks = self.state["intent_parameter"].get("sub_tasks", [])
        if 0 <= chosen_task_index < len(sub_tasks):
            task_ref = sub_tasks[chosen_task_index]
            if task_ref.get("status", "active") == 'active':
                task_ref['status'] = 'completed'
                print(f"状态更新: 任务 {chosen_task_index} ('{task_ref.get('sub_task')}') 已完成。")
                logger.info(f"任务 {chosen_task_index} ('{task_ref.get('sub_task')}') 已标记为 'completed' (进入缓冲期)。")
                self._save_state()
            else:
                logger.warning(f"尝试完成任务 {chosen_task_index}，但其状态不为 'active' (当前: {task_ref.get('status')})。")
        else:
            logger.warning(f"来自 '\\true' 的 chosen_sub_task 索引 {chosen_task_index} 无效。")

    def update_task_interaction_turn(self, task_index: int, user_input: str):
        if not self.state.get("intent_parameter"): return
        sub_tasks = self.state["intent_parameter"].get("sub_tasks", [])
        if 0 <= task_index < len(sub_tasks):
            task_ref = sub_tasks[task_index]
            if 'history' not in task_ref or not isinstance(task_ref['history'], list):
                task_ref['history'] = [task_ref.get("sub_task")]
            task_ref['history'].append(user_input)
            task_ref['last_interacted_turn'] = self.state['turn_count']
            logger.info(f"已更新任务 {task_index} 的最后交互轮次为 {self.state['turn_count']}并追记history。")
            self._save_state()

# --- API客户端与解析逻辑 ---
class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: int, temperature: Optional[float] = None, penalty: Optional[float] = None):
        self.base_url, self.api_key, self.model, self.timeout = base_url, api_key, model, timeout
        self.temperature, self.penalty = temperature, penalty
        self.chat_path = "/chat/completions"
        self.headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _handle_stream_response(self, response: requests.Response) -> Generator[str, None, None]:
        """处理LLM的SSE流式响应"""
        for line in response.iter_lines():
            if line:
                line_str = line.decode('utf-8')
                if line_str.startswith('data: '):
                    data_str = line_str[len('data: '):]
                    if data_str.strip() == '[DONE]':
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data.get('choices', [{}])[0].get('delta', {})
                        content_chunk = delta.get('content')
                        if content_chunk:
                            yield content_chunk
                    except json.JSONDecodeError:
                        logger.warning(f"无法解析LLM流中的JSON数据: {data_str}")
                        continue
    
    def _execute_llm_request(self, step_name: str, system_prompt: str, messages: List[Dict[str, str]], stream: bool, prefix: str = "") -> str:
        """执行单步LLM调用，支持流式和非流式，并增加了重试逻辑"""
        logger.info(f"--- LLM 调用 请求 ({step_name}) ---")
        
        step_messages = [{"role": "system", "content": system_prompt}] + messages
        if prefix:
            step_messages.append({"role": "assistant", "content": prefix, "prefix": True})

        payload: Dict[str, Any] = {"model": self.model, "messages": step_messages, "stream": stream}
        if self.temperature is not None: payload["temperature"] = self.temperature
        if self.penalty is not None: payload["repetition_penalty"] = self.penalty
        
        logger.debug(f"LLM请求URL: {self.base_url + self.chat_path}")
        logger.debug(f"LLM请求体 ({step_name}):\n{format_body_for_log(payload)}")
        
        max_retries = 3
        retry_delay = 1  # seconds

        for attempt in range(max_retries):
            try:
                start_time = time.time()
                response = requests.post(self.base_url + self.chat_path, json=payload, headers=self.headers, timeout=self.timeout, stream=stream)
                response.raise_for_status()
                
                content = ""
                if stream:
                    ttft = None
                    if "LLM 文本回复" in step_name:
                        print("L: ", end='', flush=True)
                    
                    content_parts = []
                    for chunk in self._handle_stream_response(response):
                        if ttft is None:
                            ttft = time.time()
                        if "LLM 文本回复" in step_name:
                            print(chunk, end='', flush=True)
                        content_parts.append(chunk)
                    
                    if "LLM 文本回复" in step_name:
                        print() # 换行
                    content = "".join(content_parts)
                    total_elapsed = time.time() - start_time
                    ttft_elapsed = (ttft - start_time) if ttft else 0
                    logger.info(f"--- LLM 调用 响应 ({step_name}, 响应状态码: {response.status_code}, TTFT: {ttft_elapsed:.2f}s, 总耗时: {total_elapsed:.2f}s) ---")
                else: # 非流式
                    data = response.json()
                    logger.debug(f"LLM响应体 ({step_name}):\n{format_body_for_log(data)}")
                    content = data.get('choices', [{}])[0].get('message', {}).get('content', '')
                    total_elapsed = time.time() - start_time
                    logger.info(f"--- LLM 调用 响应 ({step_name}, 响应状态码: {response.status_code}, 总耗时: {total_elapsed:.2f}s) ---")

                return content # 成功，跳出循环

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                logger.warning(f"LLM Chat请求失败 ({step_name}, 尝试 {attempt + 1}/{max_retries}): {e}. 将在 {retry_delay} 秒后重试...")
                if attempt + 1 == max_retries:
                    logger.error(f"LLM Chat请求在 {max_retries} 次尝试后仍然失败 ({step_name})。")
                    raise
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            except Exception as e:
                logger.error(f"LLM Chat请求发生意外错误 ({step_name}): {e}", exc_info=True)
                raise
        return "" # 如果所有重试都失败，返回空字符串


    def generate_text_reply(self, messages: List[Dict[str, str]], base_system_prompt: str) -> str:
        """仅生成对话文本 (流式)"""
        cleaned_messages = []
        for msg in messages:
            if msg.get('role') == 'assistant':
                cleaned_content = _clean_llm_response_for_history(msg.get('content', ''))
                cleaned_messages.append({'role': 'assistant', 'content': cleaned_content})
            else:
                cleaned_messages.append(msg)
        
        return self._execute_llm_request("LLM 文本回复", base_system_prompt, cleaned_messages, stream=True)

    def generate_params(self, step_name: str, system_prompt: str, messages: List[Dict[str, str]], prefix: str) -> str:
        """为续写参数单独封装的方法 (非流式)"""
        return self._execute_llm_request(step_name, system_prompt, messages, stream=False, prefix=prefix)


def do_query_intent(url: str, query_body: Dict[str, Any], timeout: int, stage: str) -> Tuple[requests.Response, float]:
    """
    发起意图识别请求。
    返回响应对象和请求开始的时间戳。
    """
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    logger.info(f"--- {stage} ---")
    logger.debug(f"意图识别请求URL: {url}")
    logger.debug(f"意图识别请求体:\n{format_body_for_log(query_body)}")
    
    start_time = time.time()
    try:
        response = requests.post(url, json=query_body, headers=headers, stream=True, timeout=timeout)
        response.raise_for_status()
        logger.info(f"意图识别响应状态码: {response.status_code} (流式连接已建立)")
        return response, start_time
    except requests.exceptions.RequestException as e:
        logger.error(f"意图识别请求失败: {e}", exc_info=True)
        raise

def parse_stream_response(response: requests.Response) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    current_event: Dict[str, Any] = {}
    for line in response.iter_lines():
        line_str = line.decode('utf-8', errors='replace').strip()
        if not line_str:
            if current_event: events.append(current_event); current_event = {}
            continue
        if line_str.startswith("event:"): current_event["event"] = line_str[len("event:"):].strip()
        elif line_str.startswith("data:"):
            data_str = line_str[len("data:"):].strip()
            if data_str:
                data_str = data_str.lstrip('\ufeff')
                try: current_event["data"] = json.loads(data_str)
                except json.JSONDecodeError: current_event["data"] = data_str
    if current_event: events.append(current_event)
    return events

def _process_intent_response(resp: requests.Response, start_time: float, config: Dict[str, Any], stage: str) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    处理意图识别的流式响应，并返回prompt_data和final_parameter_event。
    """
    prompt_data, final_parameter_event = None, None
    
    events = parse_stream_response(resp)
    elapsed_time = time.time() - start_time

    logger.info(f"--- {stage.replace('请求', '响应')} (总耗时: {elapsed_time:.2f}s) ---")
    logger.debug(f"意图识别响应体:\n{format_body_for_log(events)}")

    for event in events:
        if event.get("data"): final_parameter_event = event.get('data')
        if event.get("event") == "intent_prompt" and event.get("data"):
            try:
                prompt_data = event.get("data").get("data")
            except Exception: pass
            
    return prompt_data, final_parameter_event

def _build_prompts_for_subtask(sub_task: Dict[str, Any], all_prompts_map: Dict[str, Any], config: Dict[str, Any]) -> Tuple[str, str, set]:
    """为单个子任务构建核心和全部参数的system prompt，并返回核心参数名集合"""
    base_system_prompt = config["prompts"]["system_prompt"]
    prompt_prefix = config["prompts"].get("intent_prompt_prefix", "")
    prompt_suffix = config["prompts"].get("intent_prompt_suffix", "")
    prompt_config = config.get("intent_prompt_parameters", {})

    prompt_parts_core = []
    prompt_parts_full = []
    enabled_params_core = set()

    # 1. 确定当前子任务涉及的所有意图
    detected_intents = set(sub_task.get("intents", []))
    
    # 2. 构建全部参数的prompts
    prompt_parts_full.extend(all_prompts_map.get(key, [""])[0] for key in sorted(all_prompts_map.keys()))

    # 3. 如果启用了动态配置，则构建核心参数的prompts
    if prompt_config.get("enabled", False):
        config_mapping = prompt_config.get("parameters_by_intent", {})
        for intent_name in detected_intents:
            params_for_intent = config_mapping.get(intent_name, {})
            for param, is_enabled in params_for_intent.items():
                if is_enabled:
                    enabled_params_core.add(param)
        
        logger.info(f"为子任务 '{sub_task.get('sub_task')}' 构建核心Prompt，参数: {sorted(list(enabled_params_core))}")
        prompt_parts_core.extend(all_prompts_map.get(key, [""])[0] for key in sorted(all_prompts_map.keys()) if key in enabled_params_core)

    # 4. 格式化并返回两个完整的system prompt
    system_prompt_core = base_system_prompt
    prompt_str_core = "".join(prompt_parts_core)
    if prompt_str_core.strip():
        system_prompt_core += f"\n\n{prompt_prefix}\n{prompt_str_core}\n{prompt_suffix}"

    system_prompt_full = base_system_prompt
    prompt_str_full = "".join(prompt_parts_full)
    if prompt_str_full.strip():
        system_prompt_full += f"\n\n{prompt_prefix}\n{prompt_str_full}\n{prompt_suffix}"

    return system_prompt_core, system_prompt_full, enabled_params_core

def extract_params_as_string(llm_response_content: str) -> str:
    """
    从LLM续写的内容中提取<intent>内的所有参数行，作为一个由\n分隔的字符串返回。
    """
    if not llm_response_content:
        return ""

    match = re.search(r'<intent>(.*?)</intent>', llm_response_content, re.DOTALL)
    if not match:
        logger.warning("健壮性解析：在LLM响应中未找到 <intent>...</intent> 块。")
        # FIX START: 尝试将整个响应作为JSON解析
        try:
            # 假设整个响应（或其主要部分）是一个JSON字符串
            cleaned_content = llm_response_content.strip()
            # 查找第一个 { 和最后一个 }
            start_brace = cleaned_content.find('{')
            end_brace = cleaned_content.rfind('}')
            if start_brace != -1 and end_brace != -1 and start_brace < end_brace:
                json_str = cleaned_content[start_brace:end_brace+1]
                data = json.loads(json_str)
                # 将JSON转换回类似XML的格式，或至少是纯文本
                lines = []
                for intent, params in data.items():
                    if isinstance(params, dict):
                        for key, value in params.items():
                            lines.append(f"<{key.upper()}_RESULT>{value}</{key.upper()}_RESULT>")
                if lines:
                    logger.info("健壮性解析：成功从JSON响应中回退并提取参数。")
                    return "\n".join(lines)
            return ""
        except (json.JSONDecodeError, TypeError):
             return "" # 如果不是JSON，则返回空
        # FIX END

    content = match.group(1).strip()
    
    params_list = [line.strip() for line in content.split('\n') if line.strip() and '<' in line and '>' in line]
    
    if params_list:
        logger.info(f"健壮性解析：成功提取 {len(params_list)} 个参数行。")
        return "\n".join(params_list)
    else:
        logger.warning("健壮性解析：未能从intent块中提取任何有效的参数行。")
        return ""

def _merge_final_parameters(core_params: Dict[str, Any], full_params: Dict[str, Any], core_param_names: set) -> Dict[str, Any]:
    """
    合并两版最终参数，以全部参数为基础，仅用核心参数结果覆盖config中为true的字段。
    """
    if not full_params:
        return core_params or {}
    if not core_params:
        return full_params

    merged = json.loads(json.dumps(full_params))

    for intent_type, params in core_params.items():
        if intent_type in merged and isinstance(params, dict):
            for param_key, param_value in params.items():
                # 只用在config中标记为true的参数进行覆盖
                if param_key in core_param_names:
                    merged[intent_type][param_key] = param_value
    
    logger.info("参数合并完成，根据config配置，核心参数优先。")
    logger.debug(f"合并前 (核心): {json.dumps(core_params, ensure_ascii=False, indent=2)}")
    logger.debug(f"合并前 (全部): {json.dumps(full_params, ensure_ascii=False, indent=2)}")
    logger.debug(f"核心参数列表: {sorted(list(core_param_names))}")
    logger.debug(f"合并后: {json.dumps(merged, ensure_ascii=False, indent=2)}")
    
    return merged

# FIX START: 修改函数签名以返回生成的参数字符串
def _process_one_sub_task(
    sub_task_info: Dict[str, Any], 
    initial_content: str, 
    messages_history: List[Dict[str, str]],
    prompt_data: Dict[str, Any],
    config: Dict[str, Any]
) -> Tuple[int, Dict[str, Any], str]:
    """
    完整处理单个子任务的并行流程：LLM续写 -> 最终意图识别 -> 合并
    返回一个元组: (original_index, merged_params, param_string_for_history)
    """
# FIX END
    sub_task = sub_task_info['task']
    original_index = sub_task_info['original_index']
    all_prompts_map = prompt_data.get("prompts", [{}])[0]
    
    logger.info(f"--- 开始并行处理子任务 {original_index}: '{sub_task.get('sub_task')}' ---")

    # 1. 为当前子任务生成专属的prompts和核心参数列表
    system_prompt_core, system_prompt_full, core_param_names = _build_prompts_for_subtask(sub_task, all_prompts_map, config)
    
    # 2. 创建针对此子任务的特定历史记录
    task_specific_messages = messages_history.copy()
    task_specific_messages.append({"role": "user", "content": sub_task_info['user_input']})


    # 3. 并行执行LLM参数续写
    llm_client = LLMClient(
        base_url=config['api']['dashscope_base_url'],
        api_key=config['api']['dashscope_api_key'],
        model=config['api']['llm_model'],
        timeout=config['client']['llm_timeout']
    )
    completion_content_core = ""
    completion_content_full = ""
    prefix = initial_content.strip() + "\n\n<intent>"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {}
        if system_prompt_core.strip() != config["prompts"]["system_prompt"].strip():
            futures[executor.submit(llm_client.generate_params, f"LLM 核心参数续写 (任务 {original_index})", system_prompt_core, task_specific_messages, prefix)] = "core"
        if system_prompt_full.strip() != config["prompts"]["system_prompt"].strip():
            futures[executor.submit(llm_client.generate_params, f"LLM 全部参数续写 (任务 {original_index})", system_prompt_full, task_specific_messages, prefix)] = "full"
        
        for future in as_completed(futures):
            task_type = futures[future]
            try:
                result = future.result()
                if task_type == "core": completion_content_core = result
                elif task_type == "full": completion_content_full = result
            except Exception as e:
                logger.error(f"LLM参数续写任务 ({task_type}, 任务 {original_index}) 失败: {e}", exc_info=True)

    # 4. 提取参数字符串
    param_string_core = extract_params_as_string(completion_content_core)
    param_string_full = extract_params_as_string(completion_content_full)

    # 5. 并行执行最终意图识别
    final_params_core = {}
    final_params_full = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_to_type = {}
        if param_string_core:
            future_to_type[executor.submit(process_final_intent_request, f"核心参数 (任务 {original_index})", param_string_core, True, sub_task, original_index, sub_task_info['user_input'], prompt_data, config)] = "core"
        if param_string_full:
            future_to_type[executor.submit(process_final_intent_request, f"全部参数 (任务 {original_index})", param_string_full, True, sub_task, original_index, sub_task_info['user_input'], prompt_data, config)] = "full"

        for future in as_completed(future_to_type):
            task_type = future_to_type[future]
            try:
                result = future.result()
                if task_type == "core": final_params_core = result
                elif task_type == "full": final_params_full = result
            except Exception as exc:
                logger.error(f'最终意图识别任务 ({task_type}, 任务 {original_index}) 生成了异常: {exc}', exc_info=True)

    # 6. 合并结果
    merged_params = _merge_final_parameters(final_params_core.get(original_index, {}), final_params_full.get(original_index, {}), core_param_names)
    logger.info(f"--- 子任务 {original_index} 处理完成 ---")

    # FIX START: 返回从LLM获取的原始参数字符串，以便存入历史记录
    # 优先使用 "全部参数" 的结果，因为它更完整；如果失败则回退到 "核心参数"
    param_string_for_history = param_string_full if param_string_full else param_string_core
    return original_index, merged_params, param_string_for_history
    # FIX END

def process_final_intent_request(
    name: str, 
    params_string: str, 
    is_follow_up: bool, 
    current_task_ref: Dict[str, Any],
    task_original_index: int,
    user_input: str, 
    prompt_data: Dict[str, Any], 
    config: Dict[str, Any]
) -> Dict[int, Any]:
    """处理一批LLM生成的参数，调用最终意图确认接口，并返回最终的意图参数"""
    final_params = {}
    
    # 优化：创建精简版的prompts用于最终请求
    simplified_prompts = {}
    original_prompts_list = prompt_data.get("prompts", [])
    if original_prompts_list and isinstance(original_prompts_list[0], dict):
        original_prompts = original_prompts_list[0]
        for key, value in original_prompts.items():
            if isinstance(value, list) and len(value) > 1:
                simplified_prompts[key] = ["", value[1]]

    if not params_string:
        logger.warning(f"空的参数字符串，跳过最终意图确认 ({name})")
        return {}

    final_intent_body = {
        "user_input": user_input, "return_prompt": True,
        "params": params_string,
        "prompts": simplified_prompts,
        "user_intent": current_task_ref.get("intents", [])
    }

    stage_name = f"最终意图确认请求 ({name})"
    resp, start_time = do_query_intent(config["api"]["intent_url"], final_intent_body, config["client"]["intent_timeout"], stage_name)
    _, final_param_event = _process_intent_response(resp, start_time, config, stage_name.replace("请求", "响应"))

    if final_param_event:
        try:
            # 从正确的路径提取最终参数
            final_params_data = final_param_event.get('data', {}).get('prompt_params')
            if not final_params_data: # 后备方案，兼容旧格式
                final_params_data = final_param_event.get('data', {}).get('parameter', {}).get('sub_tasks', [])[0].get('parameter')

            if final_params_data:
                logger.info(f"任务 '{current_task_ref.get('sub_task')}' 的最终参数已获取 ({name})。")
                final_params[task_original_index] = final_params_data
        except (IndexError, TypeError, AttributeError) as e:
            logger.warning(f"无法从最终意图识别响应中为任务 '{current_task_ref.get('sub_task')}' ({name}) 提取参数: {e}")

    return final_params

# --- 主查询逻辑 ---
def query(user_input: str, config: Dict[str, Any], state_manager: ConversationStateManager, true_flag: bool, results_list: List[Dict]):
    logger.info(f"======== 开始查询: \"{user_input}\" (true_flag={true_flag}) ========")
    
    current_state = state_manager.get_full_state()
    master_param_from_state = current_state.get("intent_parameter")
    
    # 阶段一: 初步意图识别
    preliminary_parameter = None
    prompt_data = None
    is_follow_up = False
    best_match_original_index = -1
    
    active_tasks = []
    if master_param_from_state and master_param_from_state.get("sub_tasks"):
        for i, task in enumerate(master_param_from_state["sub_tasks"]):
            if task.get("status", "active") != 'cleaned':
                active_tasks.append({"task": task, "original_index": i})

    if not active_tasks:
        logger.info("没有活动任务，作为新任务处理。")
        payload = {"user_input": user_input, "return_prompt": True}
        resp, start_time = do_query_intent(config["api"]["intent_url"], payload, config["client"]["intent_timeout"], "初步意图识别 请求 (新任务)")
        prompt_data, prelim_event = _process_intent_response(resp, start_time, config, "分析初步响应")
        if prelim_event: preliminary_parameter = prelim_event.get('data', {}).get('parameter')
    else:
        logger.info(f"检测到 {len(active_tasks)} 个活动任务，将逐一匹配追问意图。")
        preliminary_results = []
        with ThreadPoolExecutor(max_workers=len(active_tasks) or 1) as executor:
            future_to_idx = {}
            for task_info in active_tasks:
                task, original_idx = task_info["task"], task_info["original_index"]
                
                # 创建干净的 task副本 用于API请求
                task_for_api = json.loads(json.dumps(task))
                unwanted_keys = ['status', 'history', 'last_interacted_turn']
                for key in unwanted_keys:
                    if key in task_for_api:
                        del task_for_api[key]

                temp_master_param = {
                    "sub_tasks": [task_for_api], 
                    "history": task.get("history", [task.get("sub_task")])
                }
                payload_match = {"user_input": user_input, "return_prompt": True, "prev_parameter": temp_master_param}
                
                future = executor.submit(do_query_intent, config["api"]["intent_url"], payload_match, config["client"]["intent_timeout"], f"初步意图识别 请求 (匹配任务 {original_idx})")
                future_to_idx[future] = original_idx

            for future in as_completed(future_to_idx):
                original_idx = future_to_idx[future]
                try:
                    resp, start_time = future.result()
                    preliminary_results.append({"response": resp, "start_time": start_time, "original_index": original_idx})
                except Exception as exc:
                    logger.error(f'追问任务 {original_idx} 的初步识别请求失败: {exc}')

        best_match_result = None
        for i, result in enumerate(preliminary_results):
            p_data, p_event = _process_intent_response(result["response"], result["start_time"], config, f"分析初步响应 (任务 {result['original_index']})")
            if p_event:
                is_fu = p_event.get('data', {}).get('parameter', {}).get("intent_params", {}).get("is_follow_up", False)
                if is_fu:
                    best_match_result = {"prompt_data": p_data, "event": p_event, "original_index": result['original_index']}
                    logger.info(f"匹配成功！当前输入被识别为对任务 {result['original_index']} 的追问。")
                    break
        
        if best_match_result:
            prompt_data = best_match_result['prompt_data']
            preliminary_parameter = best_match_result['event'].get('data', {}).get('parameter')
            is_follow_up = True
            best_match_original_index = best_match_result['original_index']
        else:
            logger.info("所有追问匹配失败，作为新任务处理。")
            payload = {"user_input": user_input, "return_prompt": True}
            resp, start_time = do_query_intent(config["api"]["intent_url"], payload, config["client"]["intent_timeout"], "初步意图识别 请求 (新任务)")
            prompt_data, prelim_event = _process_intent_response(resp, start_time, config, "分析初步响应")
            if prelim_event: preliminary_parameter = prelim_event.get('data', {}).get('parameter')

    if not preliminary_parameter:
        logger.error("初步意图识别未返回有效参数，流程终止。")
        state_manager.save_final_state(user_input, "Error: No valid preliminary parameter.", master_param_from_state)
        return

    state_manager.clean_lapsed_tasks()
    
    try:
        llm_client = LLMClient(
            base_url=config['api']['dashscope_base_url'],
            api_key=config['api']['dashscope_api_key'],
            model=config['api']['llm_model'],
            timeout=config['client']['llm_timeout']
        )
        messages_history = current_state.get("llm_messages", [])
        base_system_prompt = config["prompts"]["system_prompt"]
        
        # 阶段二: LLM 文本回复
        initial_content = llm_client.generate_text_reply(messages_history + [{"role": "user", "content": user_input}], base_system_prompt)
        llm_text_for_csv = _clean_llm_response_for_history(initial_content)
        
        master_parameter_to_save = json.loads(json.dumps(master_param_from_state or {"sub_tasks": []}))
        row_data = { "input": user_input, "llm_reply": llm_text_for_csv }

        sub_tasks_from_prelim = preliminary_parameter.get("sub_tasks", [])
        if not is_follow_up:
             for task in sub_tasks_from_prelim:
                task['status'] = 'active'
                task['history'] = [task.get('sub_task')]
                task['last_interacted_turn'] = state_manager.state['turn_count']
             master_parameter_to_save['sub_tasks'].extend(sub_tasks_from_prelim)
        
        # 阶段三: 并行处理每个子任务
        tasks_to_process_info = []
        if is_follow_up:
            tasks_to_process_info.append({
                "task": master_parameter_to_save['sub_tasks'][best_match_original_index],
                "original_index": best_match_original_index,
                "user_input": user_input
            })
        else:
            start_idx = len(master_parameter_to_save['sub_tasks']) - len(sub_tasks_from_prelim)
            for i, task in enumerate(sub_tasks_from_prelim):
                tasks_to_process_info.append({
                    "task": task,
                    "original_index": start_idx + i,
                    "user_input": task.get('sub_task', user_input)
                })
        
        # FIX START: 初始化一个字典来存储从LLM返回的原始参数字符串
        generated_param_strings = {}
        # FIX END

        with ThreadPoolExecutor(max_workers=len(tasks_to_process_info) or 1) as executor:
            future_to_index = {
                executor.submit(_process_one_sub_task, task_info, initial_content, messages_history, prompt_data, config): task_info['original_index']
                for task_info in tasks_to_process_info
            }
            for future in as_completed(future_to_index):
                original_index = future_to_index[future]
                try:
                    # FIX START: 解包从 _process_one_sub_task 返回的新元组
                    _, merged_params, param_string = future.result()
                    # 存储原始参数字符串以备后用
                    generated_param_strings[original_index] = param_string
                    # FIX END
                    master_parameter_to_save['sub_tasks'][original_index]['parameter'] = merged_params

                    # 填充CSV数据
                    row_data[f'sub_task_{original_index}'] = master_parameter_to_save['sub_tasks'][original_index].get('sub_task')
                    if isinstance(merged_params, dict):
                        for param_type, params_dict in merged_params.items():
                            row_data[f'param_type_{original_index}'] = param_type
                            if isinstance(params_dict, dict):
                                for key, value in params_dict.items():
                                    row_data[f'{key}_{original_index}'] = value
                            break
                except Exception as exc:
                    logger.error(f'子任务 {original_index} 处理失败: {exc}', exc_info=True)
        
        # FIX START: 使用原始参数字符串构建要保存到历史记录的LLM响应
        # 这可以避免在历史记录中保存JSON，从而防止在后续轮次中混淆LLM。
        full_llm_response_for_state = initial_content.strip() + "\n\n<intent>"
        # 确保按正确的顺序添加任务参数
        for task_info in tasks_to_process_info:
            idx = task_info['original_index']
            param_str = generated_param_strings.get(idx, "").strip()
            if param_str:
                 full_llm_response_for_state += f"\n{param_str}"
        full_llm_response_for_state += "\n</intent>"
        # FIX END

        state_manager.save_final_state(user_input, full_llm_response_for_state, master_parameter_to_save)
        
        if is_follow_up:
            state_manager.update_task_interaction_turn(best_match_original_index, user_input)
        
        if true_flag:
            chosen_task_index = best_match_original_index if is_follow_up else 0
            state_manager.signal_task_completion(chosen_task_index)

        results_list.append(row_data)

    except Exception as e:
        logger.error(f"主查询流程发生错误: {e}", exc_info=True)
    logger.info(f"======== 查询结束: \"{user_input}\" ========\n")


# --- 主程序入口 ---
if __name__ == "__main__":
    try:
        with open("config.yaml", "r", encoding="utf-8") as f:
            app_config = yaml.safe_load(f)
    except Exception as e:
        logger.error(f"加载或解析配置文件失败: {e}"); exit(1)

    state_filename = None
    csv_filename = None
    all_query_results = []
    
    def start_new_session():
        global state_filename, csv_filename, all_query_results, state_manager
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        state_filename = f"state_{timestamp}.json"
        csv_filename = f"results_{timestamp}.csv"
        all_query_results = []
        state_manager = ConversationStateManager(state_filename, app_config)
        logger.info(f"--- 新会话开始 ---")
        logger.info(f"状态文件: {state_filename}")
        logger.info(f"结果CSV文件: {csv_filename}")

    start_new_session()

    while True:
        mode = input("\n请选择模式: 1.手动对话 | 2.批量对话 | 3.重置会话 | q.退出\n请输入: ").strip()
        
        if mode.lower() in ['q', 'quit']:
            break

        if mode == "1":
            while True:
                raw_input = input(f"\n当前会话: {state_manager.state_file}\n请输入 (b 返回, reset 重置, 或末尾加 ' \\true' 完成任务): ").strip()
                if raw_input.lower() == 'b': break
                if raw_input.lower() == 'reset':
                    start_new_session()
                    continue
                if not raw_input: continue
                
                user_query = raw_input
                true_flag = False
                if raw_input.endswith(' \\true'):
                    user_query = raw_input[:-5].strip()
                    true_flag = True
                
                query(user_query, app_config, state_manager, true_flag, all_query_results)

                if all_query_results:
                    try:
                        df = pd.DataFrame(all_query_results)
                        core_cols = ['input', 'llm_reply']
                        param_cols = [col for col in df.columns if col not in core_cols]
                        
                        def get_sort_key(col_name):
                            parts = col_name.rsplit('_', 1)
                            if len(parts) == 2 and parts[1].isdigit():
                                index = int(parts[1])
                                prefix = parts[0]
                                order = 0
                                if prefix == 'sub_task': order = 0
                                elif prefix == 'relationship_type': order = 1
                                elif prefix == 'reason': order = 2
                                else: order = 3
                                return (index, order, prefix)
                            return (float('inf'), 0, col_name)

                        param_cols.sort(key=get_sort_key)
                        df = df[core_cols + param_cols]
                        df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
                        logger.info(f"结果已更新到 {csv_filename}")
                    except Exception as e:
                        logger.error(f"写入CSV文件失败: {e}")

        elif mode == "2":
            batch_file = input("请输入批量查询文件名 (例如: batch_queries): ").strip()
            if not batch_file.endswith('.txt'):
                batch_file += '.txt'
            if not os.path.exists(batch_file):
                logger.error(f"文件 '{batch_file}' 不存在。"); continue
            
            start_new_session()

            with open(batch_file, "r", encoding="utf-8") as f: queries = [l.strip() for l in f if l.strip()]
            
            logger.info(f"从 '{batch_file}' 加载 {len(queries)} 条查询，将作为连续对话执行。")
            for i, raw_input in enumerate(queries):
                user_query = raw_input
                true_flag = False
                if raw_input.endswith('\\true'):
                    user_query = raw_input.rsplit('\\true', 1)[0].strip()
                    true_flag = True
                
                query(user_query, app_config, state_manager, true_flag, all_query_results)
                
                if all_query_results:
                    try:
                        df = pd.DataFrame(all_query_results)
                        core_cols = ['input', 'llm_reply']
                        param_cols = [col for col in df.columns if col not in core_cols]

                        def get_sort_key(col_name):
                            parts = col_name.rsplit('_', 1)
                            if len(parts) == 2 and parts[1].isdigit():
                                index = int(parts[1])
                                prefix = parts[0]
                                order = 0
                                if prefix == 'sub_task': order = 0
                                elif prefix == 'relationship_type': order = 1
                                elif prefix == 'reason': order = 2
                                else: order = 3
                                return (index, order, prefix)
                            return (float('inf'), 0, col_name)

                        param_cols.sort(key=get_sort_key)
                        df = df[core_cols + param_cols]
                        df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
                        logger.info(f"结果已更新到 {csv_filename} (第 {i+1}/{len(queries)} 行)")
                    except Exception as e:
                        logger.error(f"写入CSV文件失败: {e}")

                time.sleep(1)
            
            logger.info(f"--- 批量查询 '{batch_file}' 执行完毕 ---")

        elif mode == "3":
            start_new_session()
            print(f"会话已重置。")
        
        else:
            print("输入无效，请重新选择。")
