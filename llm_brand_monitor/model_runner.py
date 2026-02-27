# model_runner.py

import json
import asyncio
import re
import random
from typing import List, Dict, Any
from openai import AsyncOpenAI
# 尝试直接导入 duckduckgo_search
try:
    from duckduckgo_search import DDGS
except ImportError:
    # 某些版本可能通过 ddgs 导入
    try:
        from ddgs import DDGS
    except ImportError:
        # 如果都失败，打印路径调试信息
        import sys
        print(f"Python path: {sys.path}")
        raise ImportError("Could not import duckduckgo_search or ddgs")

from config import MODEL_CONFIG, EXPERIMENT_CONFIG

class ModelRunner:
    def __init__(self, use_mock=False):
        self.use_mock = use_mock
        # 初始化 AsyncOpenAI 客户端
        api_key = MODEL_CONFIG["api_keys"].get("deepseek-chat")
        base_url = MODEL_CONFIG["base_urls"].get("deepseek-chat")
        
        if not api_key:
            print("Warning: DeepSeek API Key not found in environment variables.")
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # 定义搜索工具
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_car_portals",
                    "description": "在专业的汽车门户网站（懂车帝、汽车之家）搜索相关信息。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "搜索关键词"
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        ]

    async def run(self, query_text: str, model_name: str, network_enabled: bool) -> str:
        """
        异步执行单次 LLM 查询
        """
        if self.use_mock:
            return await self._mock_response(query_text, network_enabled)
        
        try:
            return await self._call_deepseek_with_tools(query_text, model_name, network_enabled)
        except Exception as e:
            print(f"Error running model {model_name}: {e}")
            return f"[Error: {str(e)}]"

    async def _call_deepseek_with_tools(self, query: str, model: str, network_enabled: bool) -> str:
        messages = [{"role": "user", "content": query}]
        
        if not network_enabled:
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=EXPERIMENT_CONFIG["temperature"],
                max_tokens=EXPERIMENT_CONFIG["max_tokens"]
            )
            return response.choices[0].message.content

        # 联网模式 - 支持多轮 Tool Call 循环
        max_turns = 3
        current_turn = 0
        
        while current_turn < max_turns:
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=EXPERIMENT_CONFIG["temperature"],
                max_tokens=EXPERIMENT_CONFIG["max_tokens"]
            )
            
            message = response.choices[0].message
            content = message.content
            
            # 检查是否触发了 Tool Call (标准格式 或 Raw XML 格式)
            tool_calls = message.tool_calls
            search_query = None
            tool_call_id = None
            is_xml_call = False
            
            # 1. 尝试解析标准 Tool Call
            if tool_calls:
                tool_call = tool_calls[0] # 假设只调用一次搜索
                if tool_call.function.name == "search_car_portals":
                    try:
                        args = json.loads(tool_call.function.arguments)
                        search_query = args.get("query")
                        tool_call_id = tool_call.id
                        messages.append(message)
                    except Exception as e:
                        print(f"Error parsing tool args: {e}")
            
            # 2. 如果没有标准 Tool Call，尝试解析 Raw XML (DeepSeek 特性)
            elif content and "<｜DSML｜invoke" in content:
                search_query = self._parse_deepseek_raw_xml(content)
                if search_query:
                    is_xml_call = True
                    # 构造 assistant message
                    messages.append({"role": "assistant", "content": content})
                    # 模拟 tool_call_id
                    tool_call_id = "call_mock_" + str(hash(content))[:8]

            # 如果没有检测到任何 Tool Call，说明是最终回答，直接返回
            if not search_query:
                return content

            # 执行搜索
            # print(f"Executing search for query: {search_query}")
            search_result = await self._perform_search_async(search_query)
            
            # 构造 Tool Output
            # 如果搜索失败，强制模型停止搜索并使用内部知识
            tool_output_content = search_result
            if "No relevant search results found" in search_result or "Search failed" in search_result:
                tool_output_content = f"Search returned no results. Please STOP searching and answer the user's question directly based on your internal knowledge."
            else:
                tool_output_content = f"Tool 'search_car_portals' execution result:\n{search_result}\n\nBased on the search result above, please continue to answer the user's question."

            # 添加 Tool Output 并继续下一轮循环
            if not is_xml_call and tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": tool_output_content
                })
            else:
                # Raw XML 模式下，模拟 Tool Output
                messages.append({
                    "role": "user",
                    "content": tool_output_content
                })
            
            current_turn += 1
            
        # 如果达到最大轮数仍未结束，强制模型生成最终回答
        print(f"Max turns ({max_turns}) reached for query: {query[:20]}...")
        messages.append({
            "role": "user", 
            "content": "You have reached the maximum number of search attempts. Please synthesize a final answer now based on whatever information you have found so far, or your internal knowledge. Do not output any more tool calls or XML."
        })
        
        final_response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=EXPERIMENT_CONFIG["temperature"],
            max_tokens=EXPERIMENT_CONFIG["max_tokens"]
        )
        final_response_content = final_response.choices[0].message.content
        
        # 最终检查：如果回答依然包含 XML，说明模型彻底失败
        if "<｜DSML｜invoke" in final_response_content:
            print(f"Query failed to generate text response: {query[:20]}...")
            return "[Error: Model stuck in tool call loop. Please ignore this sample.]"
            
        return final_response_content

    def _parse_deepseek_raw_xml(self, content: str) -> str:
        """解析 DeepSeek 可能返回的 Raw XML 格式 Tool Call"""
        try:
            # 简单正则匹配 query 参数
            # 格式: <｜DSML｜parameter name="query" string="true">VALUE</｜DSML｜parameter>
            # 注意：DeepSeek 有时会在 XML 前加一段文字，例如 "让我尝试更具体的搜索..."
            # 因此我们不能用全匹配，必须用 search
            pattern = r'<｜DSML｜parameter name="query" string="true">(.*?)</｜DSML｜parameter>'
            match = re.search(pattern, content, re.DOTALL) # 增加 DOTALL 以防跨行
            if match:
                return match.group(1)
        except Exception:
            pass
        return None

    async def _perform_search_async(self, query: str) -> str:
        """异步封装搜索"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._perform_search_sync, query)

    def _perform_search_sync(self, query: str) -> str:
        """同步搜索逻辑 (带重试和随机延时)"""
        # 随机延时 1.0 - 3.0 秒，避免触发 Rate Limit
        import time
        time.sleep(random.uniform(1.0, 3.0))
        
        site_query = f"{query} site:dongchedi.com OR site:autohome.com.cn"
        results = []
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                with DDGS() as ddgs:
                    # 尝试使用 html backend，通常更稳定
                    # 注意：ddgs API 可能随版本变化，如果 backend 参数不支持，会报错，这里做个保护
                    try:
                        ddgs_gen = ddgs.text(site_query, max_results=5, backend="html")
                    except TypeError:
                        ddgs_gen = ddgs.text(site_query, max_results=5)
                        
                    if ddgs_gen:
                        for r in ddgs_gen:
                            results.append(f"Title: {r['title']}\nSnippet: {r['body']}\nSource: {r['href']}")
                break # Success
            except Exception as e:
                # print(f"Search attempt {attempt+1} failed: {e}")
                if attempt == max_retries - 1:
                    return f"Search failed after {max_retries} attempts: {str(e)}"
                time.sleep(random.uniform(2.0, 5.0)) # Wait longer before retry
            
        if not results:
            return "No relevant search results found."
        return "\n\n".join(results)


    async def _mock_response(self, query, network):
        await asyncio.sleep(0.1)
        if network:
            return f"Mock response with network ON for {query}"
        return f"Mock response with network OFF for {query}"
