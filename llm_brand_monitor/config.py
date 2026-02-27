# config.py

import os
from dotenv import load_dotenv

# 加载环境变量 (特别是 DeepSeek Key)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))

# 实验基本配置
EXPERIMENT_CONFIG = {
    "num_samples": 2,  # 每个 Query 重复次数
    "temperature": 0.2,  # 固定温度
    "max_tokens": 1024, # 增加长度以容纳搜索思考
    "max_concurrency": 5, # 降低并发数以避免 Rate Limit
    "queries_per_combination": 3, #  总共 5x4x4x3 = 240 条
}

# 品牌配置 (包含主要竞品)
BRAND_CONFIG = {
    "monitored_brands": [
        {"name": "比亚迪", "aliases": ["BYD"]},
        {"name": "问界", "aliases": ["AITO", "M5", "M7", "M9"]},
        {"name": "智己", "aliases": ["IM", "L7", "LS7", "LS6", "L6"]},
        {"name": "特斯拉", "aliases": ["Tesla", "Model 3", "Model Y"]},
        {"name": "理想", "aliases": ["Li Auto", "L7", "L8", "L9"]},
        {"name": "蔚来", "aliases": ["NIO", "ET5", "ET7", "ES6", "ES8"]}
    ]
}

# 样本维度定义 (5x4x4)
QUERY_DIMENSIONS = {
    "categories": [
        "购车推荐", 
        "参数对比", 
        "技术科普", 
        "市场行情", 
        "售后口碑"
    ],
    "price_ranges": [
        "10-20万", 
        "20-30万", 
        "30-50万", 
        "50万以上"
    ],
    "car_types": [
        "轿车", 
        "SUV", 
        "MPV", 
        "跑车"
    ]
}

# 模型配置
MODEL_CONFIG = {
    "models": ["deepseek-chat"],
    "api_keys": {
        "deepseek-chat": os.getenv("deepseek"),
    },
    "base_urls": {
        "deepseek-chat": "https://api.deepseek.com",
    }
}

# 数据库配置
DB_CONFIG = {
    "db_path": "results_sov_2000.db",
    "table_name": "experiment_results"
}
