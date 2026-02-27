# llm_brand_monitor/inspect_missed_brands.py

import sqlite3
import pandas as pd
from collections import Counter
from config import BRAND_CONFIG, DB_CONFIG

# 定义潜在的“漏网之鱼”品牌关键词
# 这里列出目前未在 config.py 中但可能高频出现的品牌
POTENTIAL_MISSED_BRANDS = {
    "小米": ["小米", "SU7", "Xiaomi"],
    "极氪": ["极氪", "Zeekr", "001", "007", "009"],
    "小鹏": ["小鹏", "Xpeng", "G6", "G9", "P7"],
    "零跑": ["零跑", "Leapmotor", "C10", "C11"],
    "腾势": ["腾势", "D9", "N7"],
    "深蓝": ["深蓝", "Deepal", "SL03", "S7"],
    "阿维塔": ["阿维塔", "Avatr", "11", "12"],
    "极越": ["极越", "Jiyue"],
    "宝马": ["宝马", "BMW"],
    "奔驰": ["奔驰", "Mercedes"],
    "奥迪": ["奥迪", "Audi"],
}

def inspect_responses():
    print(f"正在检查数据库: {DB_CONFIG['db_path']} ...")
    
    conn = sqlite3.connect(DB_CONFIG['db_path'])
    # 读取所有回答文本
    df = pd.read_sql_query("SELECT response_text, network_status FROM results", conn)
    conn.close()
    
    if df.empty:
        print("数据库为空，无法分析。")
        return

    print(f"共加载 {len(df)} 条回答记录。")
    
    # 获取当前已监测的品牌列表 (用于对比)
    monitored_names = [b['name'] for b in BRAND_CONFIG['monitored_brands']]
    print(f"当前已监测品牌: {', '.join(monitored_names)}")
    
    # 统计未监测品牌的出现频次
    missed_stats = Counter()
    
    # 遍历每一条回答
    for text in df['response_text']:
        if not text: continue
        text_lower = text.lower()
        
        for brand, keywords in POTENTIAL_MISSED_BRANDS.items():
            # 只要命中任意一个关键词，就算该品牌出现一次
            for kw in keywords:
                if kw.lower() in text_lower:
                    missed_stats[brand] += 1
                    break
    
    # 输出结果
    print("\n=== 潜在漏网品牌统计 (Top 10) ===")
    print(f"{'品牌':<10} {'出现频次':<10} {'占比':<10}")
    print("-" * 35)
    
    total_samples = len(df)
    
    sorted_missed = missed_stats.most_common(10)
    for brand, count in sorted_missed:
        percentage = (count / total_samples) * 100
        print(f"{brand:<10} {count:<10} {percentage:.1f}%")
        
    print("\n建议：如果某品牌占比超过 5%，建议将其加入 config.py 的监测列表。")

if __name__ == "__main__":
    inspect_responses()
