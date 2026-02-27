# main.py

import argparse
import asyncio
from tqdm import tqdm
from config import EXPERIMENT_CONFIG, MODEL_CONFIG
from query_generator import QueryGenerator
from model_runner import ModelRunner
from brand_detector import BrandDetector
from storage import ExperimentStorage
from analyzer import ResultAnalyzer

async def run_experiment_async():
    """执行 LLM 品牌暴露监测实验 (异步版本)"""
    print("=== 开始执行 LLM 品牌暴露监测实验 (Async) ===")
    
    # 1. 初始化各模块
    storage = ExperimentStorage()
    query_gen = QueryGenerator(source_type="file") # 默认从 generated_queries.json 加载
    model_runner = ModelRunner(use_mock=False)
    detector = BrandDetector()
    
    queries = query_gen.get_queries()
    if not queries:
        print("未找到 Queries，请先运行 generate_queries.py 生成样本。")
        return

    models = MODEL_CONFIG["models"]
    repeats = EXPERIMENT_CONFIG["num_samples"]
    
    # 构建所有任务
    tasks = []
    
    # 信号量控制并发
    sem = asyncio.Semaphore(EXPERIMENT_CONFIG.get("max_concurrency", 5))
    
    print(f"Loaded {len(queries)} queries.")
    total_runs = len(queries) * len(models) * 2 * repeats
    print(f"预计运行总次数: {total_runs} (Concurrency: {EXPERIMENT_CONFIG.get('max_concurrency', 5)})")
    
    pbar = tqdm(total=total_runs, desc="Running Experiments")
    
    async def worker(query, model, network_status, repeat_idx):
        async with sem:
            try:
                # 1. 调用模型
                response = await model_runner.run(query["text"], model, network_enabled=network_status)
                
                # 2. 检测品牌 (同步操作)
                metrics = detector.analyze(response)
                
                # 3. 构造结果数据
                result_data = {
                    "query_id": query["id"],
                    "query_text": query["text"],
                    "query_category": query["category"],
                    "price_range": query.get("price_range", "unknown"),
                    "car_type": query.get("car_type", "unknown"),
                    "model_version": model,
                    "network_status": "ON" if network_status else "OFF",
                    "repetition_idx": repeat_idx,
                    "response_text": response,
                    **metrics
                }
                
                # 4. 存入数据库 (SQLite 需要在主线程或加锁，这里简单起见每次连接都新建)
                # storage.save_result 内部是新建连接，线程安全取决于 SQLite 模式，通常 WAL 模式支持较好并发
                # 但为了安全，可以使用 run_in_executor 或者直接调用
                storage.save_result(result_data)
                
            except Exception as e:
                print(f"Error processing query {query['id']}: {e}")
            finally:
                pbar.update(1)

    # 生成所有任务
    for query in queries:
        for model in models:
            # Step 1: Network ON
            for i in range(repeats):
                tasks.append(worker(query, model, True, i))
                
            # Step 2: Network OFF
            for i in range(repeats):
                tasks.append(worker(query, model, False, i))
                
    # 并发执行
    await asyncio.gather(*tasks)
                
    pbar.close()
    print("\n实验数据采集完成。")
    
    # 3. 生成分析报告
    analyzer = ResultAnalyzer(storage)
    analyzer.generate_report()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Brand Exposure Monitor")
    parser.add_argument("--clear-db", action="store_true", help="Clear existing results before running")
    args = parser.parse_args()
    
    if args.clear_db:
        print("Clearing database...")
        ExperimentStorage().clear_results()
        
    asyncio.run(run_experiment_async())
