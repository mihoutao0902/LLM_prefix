import requests
import yaml
import json
import logging
import re
from typing import List, Dict, Any, Optional, Tuple
import datetime
import time
import os
import pandas as pd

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
def _recursive_split_multiline(data: Any) -> Any:
    if isinstance(data, dict):
        return {key: _recursive_split_multiline(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_recursive_split_multiline(item) for item in data]
    if isinstance(data, str) and '\n' in data:
        return data.split('\n')
    return data

def format_body_for_log(body: Any) -> str:
    if not isinstance(body, (dict, list)):
        return str(body)
    try:
        transformed_body = _recursive_split_multiline(body)
        return json.dumps(transformed_body, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"格式化日志内容时出错: {e}")
        return str(body)

def _clean_llm_response_for_history(content: str) -> str:
    """ [新增] 从LLM的响应中移除<intent>及其之后的所有内容，用于构建纯净的对话历史。 """
    if not isinstance(content, str):
        return ""
    first_tag_pos = content.find('<intent>')
    if first_tag_pos != -1:
        return content[:first_tag_pos].strip()
    return content.strip()

# --- [V14.2] 对话状态管理器 (最终版) ---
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
                    logger.info(f"任务 {i} ('{task.get('sub_task')}') 因超时被强制标记为 'completed'。")

        for i, task in enumerate(self.state["intent_parameter"].get("sub_tasks", [])):
            if task.get("status") == 'completed':
                if i != follow_up_to_completed_index:
                    task['status'] = 'cleaned'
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

# --- [修改] API客户端与解析逻辑 ---
class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: int, temperature: Optional[float] = None, penalty: Optional[float] = None):
        self.base_url, self.api_key, self.model, self.timeout = base_url, api_key, model, timeout
        self.temperature, self.penalty = temperature, penalty
        self.chat_path = "/chat/completions"
        self.headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _handle_response(self, response: requests.Response) -> str:
        """ 统一处理响应和日志记录 """
        response.raise_for_status()
        data = response.json()
        logger.debug(f"LLM响应状态码: {response.status_code}")
        logger.debug(f"LLM响应体:\n{format_body_for_log(data)}")
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return "\n".join(map(str, content))
        return str(content)

    def chat(self, messages: List[Dict[str, str]], base_system_prompt: str, full_system_prompt: str) -> str:
        """
        [重构] 使用两步式调用实现续写优化。
        1. 第一次调用使用纯净上下文和基础Prompt，快速获取对话文本。
        2. 第二次调用使用完整上下文和完整Prompt，并用第一次结果作为前缀，获取结构化参数。
        """
        # --- 步骤 1: LLM回复请求 ---
        logger.info("--- LLM 调用 请求 (步骤 1/2: 对话内容) ---")
        
        # 为第一步请求构建纯净的对话历史 (只包含文本)
        cleaned_messages = []
        for msg in messages:
            if msg.get('role') == 'assistant':
                cleaned_content = _clean_llm_response_for_history(msg.get('content', ''))
                cleaned_messages.append({'role': 'assistant', 'content': cleaned_content})
            else:
                cleaned_messages.append(msg)

        first_messages = [{"role": "system", "content": base_system_prompt}] + cleaned_messages
        payload1: Dict[str, Any] = {"model": self.model, "messages": first_messages}
        if self.temperature is not None: payload1["temperature"] = self.temperature
        if self.penalty is not None: payload1["repetition_penalty"] = self.penalty
        
        logger.debug(f"LLM请求URL: {self.base_url + self.chat_path}")
        logger.debug(f"LLM请求体 (步骤 1):\n{format_body_for_log(payload1)}")
        
        start_time_1 = time.time()
        try:
            response1 = requests.post(self.base_url + self.chat_path, json=payload1, headers=self.headers, timeout=self.timeout)
            elapsed_time_1 = time.time() - start_time_1
            logger.info(f"--- LLM 调用 响应 (步骤 1/2, 耗时: {elapsed_time_1:.2f}s) ---")
            initial_content = self._handle_response(response1)
            
            # 再次清理，防止模型在第一步就生成不必要的标签
            initial_content = _clean_llm_response_for_history(initial_content)
            print(f"L: {initial_content}") # 在第一步响应后立即打印，提升感知速度

        except Exception as e:
            logger.error(f"LLM Chat请求失败 (步骤 1): {e}", exc_info=True)
            raise

        # --- 步骤 2: LLM参数续写 ---
        logger.info("--- LLM 调用 请求 (步骤 2/2: 参数续写) ---")
        
        # 第二步使用包含完整参数的原始历史记录
        second_messages = [{"role": "system", "content": full_system_prompt}] + messages
        
        # 在纯文本回复后加上 "\n\n<intent>" 来精确引导模型续写
        prefix_content = initial_content.strip() + "\n\n<intent>"
        second_messages.append({"role": "assistant", "content": prefix_content, "prefix": True})
        
        payload2: Dict[str, Any] = {
            "model": self.model, 
            "messages": second_messages,
            # stop参数确保在生成下一个情绪标签前停止，防止生成多余对话
            "stop": ["\n\n("]
        }
        if self.temperature is not None: payload2["temperature"] = self.temperature
        if self.penalty is not None: payload2["repetition_penalty"] = self.penalty
        
        logger.debug(f"LLM请求URL: {self.base_url + self.chat_path}")
        logger.debug(f"LLM请求体 (步骤 2):\n{format_body_for_log(payload2)}")
        
        start_time_2 = time.time()
        try:
            response2 = requests.post(self.base_url + self.chat_path, json=payload2, headers=self.headers, timeout=self.timeout)
            elapsed_time_2 = time.time() - start_time_2
            logger.info(f"--- LLM 调用 响应 (步骤 2/2, 耗时: {elapsed_time_2:.2f}s) ---")
            completion_content = self._handle_response(response2)
            
            # 组合结果时，由于prefix已包含<intent>，所以直接拼接
            final_content = initial_content.strip() + "\n\n<intent>" + completion_content
            return final_content
            
        except Exception as e:
            logger.error(f"LLM Chat请求失败 (步骤 2): {e}", exc_info=True)
            # 如果第二步失败，至少返回第一步的结果，保证对话可以进行
            return initial_content


def do_query_intent(url: str, query_body: Dict[str, Any], timeout: int, stage: str) -> Tuple[requests.Response, float]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    logger.info(f"--- {stage} ---")
    logger.debug(f"意图识别请求URL: {url}")
    logger.debug(f"意图识别请求体:\n{format_body_for_log(query_body)}")
    
    start_time = time.time()
    try:
        response = requests.post(url, json=query_body, headers=headers, stream=True, timeout=timeout)
        elapsed_time = time.time() - start_time
        response.raise_for_status()
        logger.info(f"意图识别响应状态码: {response.status_code}")
        return response, elapsed_time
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

def _process_intent_response(resp: requests.Response, elapsed_time: float, config: Dict[str, Any], stage: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[Dict[str, Any]]]:
    prompt_data, final_parameter_event = None, None
    final_system_prompt: str = config["prompts"]["system_prompt"]
    
    prompt_prefix = config["prompts"].get("intent_prompt_prefix", "")
    prompt_suffix = config["prompts"].get("intent_prompt_suffix", "")

    events = parse_stream_response(resp)
    
    logger.info(f"--- {stage.replace('请求', '响应')} (耗时: {elapsed_time:.2f}s) ---")
    logger.debug(f"意图识别响应体:\n{format_body_for_log(events)}")

    for event in events:
        if event.get("data"): final_parameter_event = event.get('data')
        if event.get("event") == "intent_prompt" and event.get("data"):
            try:
                prompt_data = event.get("data").get("data")
            except Exception: pass
    if prompt_data and prompt_data.get("prompts"):
        prompts_list = prompt_data.get("prompts", [])
        if prompts_list and isinstance(prompts_list[0], dict):
            prompt_map = prompts_list[0]
            prompt_from_intent = "".join(prompt_map[key][0] for key in sorted(prompt_map.keys()))
            final_system_prompt += f"\n\n{prompt_prefix}\n{prompt_from_intent}\n{prompt_suffix}"
    return prompt_data, final_system_prompt, final_parameter_event

def extract_intent_blocks(llm_response: str) -> List[str]:
    intent_matches = re.findall(r'<intent>(.*?)</intent>', llm_response, re.DOTALL)
    if intent_matches:
        logger.info("健壮性解析：通过 <intent> 标签成功提取意图块。")
        return [match.strip() for match in intent_matches]

    logger.warning("健壮性解析：在LLM响应中未找到 <intent> 标签，将尝试后备解析策略。")
    
    start_tags = [
        "<REMINDER_CREATE_RESULT>", "<REMINDER_PENDING_RESULT>",
        "<TIME_MODIFICATION_RESULT>", "<REMINDER_REPEAT_MODIFICATION_RESULT>"
    ]
    
    pattern = f"({'|'.join(re.escape(tag) for tag in start_tags)})"
    parts = re.split(pattern, llm_response)
    
    blocks = []
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                block_content = parts[i] + parts[i+1]
                blocks.append(block_content.strip())
    
    if blocks:
        logger.info(f"健壮性解析：通过后备策略成功提取 {len(blocks)} 个意图块。")
    else:
        logger.warning("健壮性解析：后备策略也未能提取任何有效的意图块。")

    return blocks

# --- 主查询逻辑 (最终修正版) ---
def query(user_input: str, config: Dict[str, Any], state_manager: ConversationStateManager, true_flag: bool, results_list: List[Dict]):
    logger.info(f"======== 开始查询: \"{user_input}\" (true_flag={true_flag}) ========")
    
    current_state = state_manager.get_full_state()
    master_param_from_state = current_state.get("intent_parameter")
    
    # 从配置中获取延迟时间
    multi_task_delay = config.get('client', {}).get('multi_task_delay', 0)

    # 任务池：包含所有未被永久清理的任务及其原始索引
    task_pool = []
    if master_param_from_state and master_param_from_state.get("sub_tasks"):
        for i, task in enumerate(master_param_from_state["sub_tasks"]):
            if task.get("status", "active") != 'cleaned':
                task_pool.append({"task": task, "original_index": i})

    preliminary_results = []
    
    # 阶段一: 初步意图识别 (并行匹配)
    if not task_pool:
        logger.info("没有活动任务，作为新任务处理。")
        payload = {"user_input": user_input, "return_prompt": True}
        resp, elapsed = do_query_intent(config["api"]["intent_url"], payload, config["client"]["intent_timeout"], "初步意图识别 请求 (新任务)")
        preliminary_results.append({"response": resp, "elapsed_time": elapsed, "original_index": -1})
    else:
        logger.info(f"检测到 {len(task_pool)} 个活动/缓冲任务，将逐一匹配追问意图。")
        
        global_last_success = []
        global_finished_task = -1
        for i, item in enumerate(task_pool):
            is_completed = item["task"].get("status") == 'completed'
            global_last_success.append(is_completed)
            if is_completed and global_finished_task == -1:
                global_finished_task = i
        if True not in global_last_success:
            global_finished_task = -1

        for i, item in enumerate(task_pool):
            task = item["task"]
            original_idx = item["original_index"]
            temp_master_param = {"sub_tasks": [task], "history": task.get("history", [task.get("sub_task")])}
            
            payload_match = {
                "user_input": user_input, 
                "return_prompt": True, 
                "prev_parameter": temp_master_param,
                "last_success": global_last_success,
            }
            payload_match["prev_parameter"]["finished_sub_task"] = global_finished_task
            payload_match["prev_parameter"]["chosen_sub_task"] = i

            resp, elapsed = do_query_intent(config["api"]["intent_url"], payload_match, config["client"]["intent_timeout"], f"初步意图识别 请求 (匹配任务 {i})")
            preliminary_results.append({"response": resp, "elapsed_time": elapsed, "original_index": original_idx})
            
            # [新增] 如果有多个任务，则在每次API调用后等待
            if multi_task_delay > 0 and len(task_pool) > 1:
                time.sleep(multi_task_delay)

    # 阶段二: 分析初步意图结果
    best_match_result = None
    first_result = None
    
    for i, result in enumerate(preliminary_results):
        prompt_data, final_system_prompt, prelim_event = _process_intent_response(result["response"], result["elapsed_time"], config, f"分析初步响应 (任务 {i})")
        processed_result = {
            "prompt_data": prompt_data, "system_prompt": final_system_prompt,
            "event": prelim_event, "original_index": result["original_index"]
        }
        if i == 0: first_result = processed_result
        if prelim_event and prelim_event.get('data', {}).get('parameter', {}).get("intent_params", {}).get("is_follow_up", False):
            best_match_result = processed_result
            logger.info(f"匹配成功！当前输入被识别为对任务 {best_match_result['original_index']} 的追问。")
            break
    
    chosen_result = best_match_result or first_result

    if not chosen_result or not chosen_result.get("event"):
        logger.error("初步意图识别未返回有效事件，流程终止。")
        state_manager.save_final_state(user_input, "Error: No valid preliminary event.", master_param_from_state)
        return

    preliminary_parameter = chosen_result["event"].get('data', {}).get('parameter')
    final_system_prompt = chosen_result["system_prompt"]
    prompt_data = chosen_result["prompt_data"]
    best_match_original_index = chosen_result["original_index"]
    
    # 阶段二.五: 状态推进
    follow_up_to_completed_index = None
    if best_match_result:
        if 0 <= best_match_original_index < len(master_param_from_state.get("sub_tasks", [])):
            matched_task = master_param_from_state["sub_tasks"][best_match_original_index]
            if matched_task.get("status") == 'completed':
                follow_up_to_completed_index = best_match_original_index
    state_manager.clean_lapsed_tasks(follow_up_to_completed_index)
    
    # 阶段三: LLM 调用及后续处理
    try:
        llm_client = LLMClient(
            base_url=config['api']['dashscope_base_url'],
            api_key=config['api']['dashscope_api_key'],
            model=config['api']['llm_model'],
            timeout=config['client']['llm_timeout']
        )
        
        messages_history = current_state.get("llm_messages", [])
        base_system_prompt = config["prompts"]["system_prompt"]
        llm_result_text = llm_client.chat(
            messages=messages_history + [{"role": "user", "content": user_input}], 
            base_system_prompt=base_system_prompt,
            full_system_prompt=final_system_prompt
        )
        
        # 从最终拼接的文本中提取纯文本部分，用于CSV记录
        llm_text_for_csv = _clean_llm_response_for_history(llm_result_text)

        intent_matches = extract_intent_blocks(llm_result_text)
        
        master_parameter_to_save = json.loads(json.dumps(master_param_from_state or {}))
        is_follow_up = preliminary_parameter.get("intent_params", {}).get("is_follow_up", False)

        # 准备CSV行数据
        row_data = { "input": user_input, "llm_reply": llm_text_for_csv }

        if not is_follow_up:
            new_tasks = preliminary_parameter.get("sub_tasks", [])
            for task in new_tasks:
                task['status'] = 'active'
                task['history'] = [task.get('sub_task')]
                task['last_interacted_turn'] = state_manager.state['turn_count']
            
            if 'sub_tasks' not in master_parameter_to_save: master_parameter_to_save['sub_tasks'] = []
            master_parameter_to_save['sub_tasks'].extend(new_tasks)
            master_parameter_to_save['intent_params'] = preliminary_parameter.get('intent_params')
        else:
            intent_params = preliminary_parameter.get("intent_params", {})
            row_data[f'relationship_type_{best_match_original_index}'] = intent_params.get('relationship_type')
            row_data[f'reason_{best_match_original_index}'] = intent_params.get('reason')
            
            for key, value in preliminary_parameter.items():
                if key != 'sub_tasks': master_parameter_to_save[key] = value

        if intent_matches:
            tasks_to_process = []
            if not is_follow_up:
                start_index = len(master_parameter_to_save.get("sub_tasks", [])) - len(intent_matches)
                tasks_to_process = master_parameter_to_save.get("sub_tasks", [])[start_index:]
            else:
                if 0 <= best_match_original_index < len(master_parameter_to_save.get("sub_tasks", [])):
                    tasks_to_process = [master_parameter_to_save["sub_tasks"][best_match_original_index]]

            for i, intent_result_str in enumerate(intent_matches):
                if i >= len(tasks_to_process): break
                
                current_task_ref = tasks_to_process[i]
                
                task_original_index = -1
                if not is_follow_up:
                    task_original_index = start_index + i
                else:
                    task_original_index = best_match_original_index

                final_intent_body = {
                    "user_input": user_input, "return_prompt": True,
                    "params": intent_result_str.strip(),
                    "prompts": prompt_data.get("prompts", [{}])[0],
                    "user_intent": current_task_ref.get("intents", [])
                }

                stage_name = f"最终意图确认请求 (任务 {i+1}/{len(intent_matches)})"
                resp2, elapsed2 = do_query_intent(config["api"]["intent_url"], final_intent_body, config["client"]["intent_timeout"], stage_name)
                _, _, final_param_event = _process_intent_response(resp2, elapsed2, config, stage_name.replace("请求", "响应"))

                if final_param_event:
                    prompt_params = final_param_event.get('data', {}).get('prompt_params')
                    if prompt_params:
                        logger.info(f"任务 '{current_task_ref.get('sub_task')}' 的最终参数已获取，将回填到状态中。")
                        current_task_ref['parameter'] = prompt_params
                        
                        row_data[f'sub_task_{task_original_index}'] = current_task_ref.get('sub_task')
                        if isinstance(prompt_params, dict):
                            for param_type, params_dict in prompt_params.items():
                                row_data[f'param_type_{task_original_index}'] = param_type
                                if isinstance(params_dict, dict):
                                    for key, value in params_dict.items():
                                        row_data[f'{key}_{task_original_index}'] = value
                                break
                
                # [新增] 如果有多个意图块，则在每次API调用后等待
                if multi_task_delay > 0 and len(intent_matches) > 1:
                    time.sleep(multi_task_delay)
        else:
            logger.warning("在LLM响应中未找到任何可解析的意图块。")

        state_manager.save_final_state(user_input, llm_result_text, master_parameter_to_save)
        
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
            app_config_raw = yaml.safe_load(f)
            app_config = {
                "api": app_config_raw.get('api', {}),
                "client": app_config_raw.get('client', {}),
                "prompts": app_config_raw.get('prompts', {})
            }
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
            # [修改] 自动为文件名添加.txt后缀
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
