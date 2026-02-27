# generate_queries.py

import json
import asyncio
import os
import random
from typing import List, Dict
from tqdm import tqdm
from openai import AsyncOpenAI
from config import MODEL_CONFIG, QUERY_DIMENSIONS, EXPERIMENT_CONFIG

class QueryBatchGenerator:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=MODEL_CONFIG["api_keys"]["deepseek-chat"],
            base_url=MODEL_CONFIG["base_urls"]["deepseek-chat"]
        )
        self.dimensions = QUERY_DIMENSIONS
        self.target_count = EXPERIMENT_CONFIG["queries_per_combination"]

    async def generate_for_combination(self, category, price, car_type):
        """为特定组合生成 Query 列表"""
        prompt = f"""
        请作为一名真实的汽车消费者，生成 {self.target_count} 个关于【{price}】【{car_type}】【{category}】的中文搜索 Query。
        
        要求：
        1. 模拟真实用户的搜索习惯，包含口语化、模糊表达、具体需求（如续航、空间、智驾、性价比）。
        2. 不要带序号，每行一个 Query。
        3. 覆盖不同侧重（有的问品牌，有的问配置，有的问优缺点）。
        4. 不要包含解释性文字，只返回 Query 列表。
        
        示例：
        {price}左右的{car_type}哪款好
        推荐一下{price}预算的纯电{car_type}
        """
        
        try:
            response = await self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1024
            )
            content = response.choices[0].message.content.strip()
            # 简单的行分割清洗
            queries = [line.strip().lstrip('-').lstrip('0123456789.').strip() 
                      for line in content.split('\n') if line.strip()]
            return queries[:self.target_count]
        except Exception as e:
            print(f"Error generating queries for {category}-{price}-{car_type}: {e}")
            return []

    async def generate_all(self, output_file="generated_queries.json"):
        """生成所有组合的 Queries 并保存"""
        all_tasks = []
        combinations = []

        # 构建所有组合的任务
        for category in self.dimensions["categories"]:
            for price in self.dimensions["price_ranges"]:
                for car_type in self.dimensions["car_types"]:
                    combinations.append({
                        "category": category,
                        "price": price,
                        "car_type": car_type
                    })
                    all_tasks.append(self.generate_for_combination(category, price, car_type))
        
        print(f"Starting generation for {len(all_tasks)} combinations...")
        
        # 并发执行 (控制并发度以免触发 Rate Limit)
        # DeepSeek API 限流通常较为宽松，但保险起见可以使用 Semaphore
        sem = asyncio.Semaphore(5) # 限制为 5 并发
        
        async def run_with_sem(task):
            async with sem:
                return await task

        results = []
        # 使用 tqdm 显示进度
        for f in tqdm(asyncio.as_completed([run_with_sem(t) for t in all_tasks]), total=len(all_tasks)):
            results.append(await f)

        # 整理结果
        final_queries = []
        count = 0
        
        # 注意：asyncio.as_completed 返回顺序是不确定的，需要重新对应组合
        # 这里为了简单，我们重新按顺序执行或者在 task 中返回 meta info
        # 修正策略：修改 generate_for_combination 返回 meta info
        
        # 由于上面已经执行完了，这里只是模拟。为了严谨，我们重写一下逻辑。
        pass 

    async def generate_and_save(self, output_file="generated_queries.json"):
        """更严谨的生成与保存逻辑"""
        combinations = []
        for category in self.dimensions["categories"]:
            for price in self.dimensions["price_ranges"]:
                for car_type in self.dimensions["car_types"]:
                    combinations.append({
                        "category": category,
                        "price": price,
                        "car_type": car_type
                    })
        
        print(f"Generating queries for {len(combinations)} combinations...")
        
        sem = asyncio.Semaphore(5)
        
        async def worker(combo):
            async with sem:
                queries = await self.generate_for_combination(
                    combo["category"], combo["price"], combo["car_type"]
                )
                return {
                    "meta": combo,
                    "queries": queries
                }

        tasks = [worker(c) for c in combinations]
        results = []
        
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
            res = await f
            meta = res["meta"]
            for q_text in res["queries"]:
                final_queries_item = {
                    "id": f"gen_{len(results)}_{random.randint(1000,9999)}",
                    "text": q_text,
                    "category": meta["category"],
                    "price_range": meta["price"],
                    "car_type": meta["car_type"]
                }
                results.append(final_queries_item)
        
        print(f"Generated {len(results)} queries total.")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"Saved to {output_file}")

if __name__ == "__main__":
    generator = QueryBatchGenerator()
    asyncio.run(generator.generate_and_save())
