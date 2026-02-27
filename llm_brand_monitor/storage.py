# storage.py
import sqlite3
import pandas as pd
import json
from datetime import datetime
from config import DB_CONFIG, BRAND_CONFIG

class ExperimentStorage:
    def __init__(self, db_path=DB_CONFIG['db_path']):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """初始化数据库表结构"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 动态生成品牌列，或者直接使用 JSON 存储品牌数据
        # 为了查询方便，我们将主要指标展平，但也保留原始 JSON
        # 考虑到品牌列表可能变动，使用 JSON 存储详细指标更灵活
        # 但为了 analyzer 方便，我们将是否提及等关键指标列出来（如果有固定需求）
        # 这里采用通用的 JSON 存储方式 + 关键字段
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                query_id TEXT,
                query_text TEXT,
                query_category TEXT,
                
                price_range TEXT,
                car_type TEXT,
                
                model_version TEXT,
                network_status TEXT,
                repetition_idx INTEGER,
                
                response_text TEXT,
                
                metrics_json TEXT, 
                
                meta_info TEXT
            )
        ''')
        
        conn.commit()
        conn.close()

    def save_result(self, data: dict):
        """保存单条实验结果"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 提取 metrics 相关的字段放入 metrics_json
        metrics = {}
        keys_to_remove = []
        for k, v in data.items():
            if k.startswith("brand_"):
                metrics[k] = v
                keys_to_remove.append(k)
        
        # 从 data 中移除 metrics 字段，避免混淆（可选，取决于调用方）
        # 这里我们假设 data 包含了所有字段，我们需要分离
        
        record = (
            datetime.now().isoformat(),
            data.get('query_id'),
            data.get('query_text'),
            data.get('query_category'),
            data.get('price_range', 'unknown'),
            data.get('car_type', 'unknown'),
            data.get('model_version'),
            data.get('network_status'),
            data.get('repetition_idx'),
            data.get('response_text'),
            json.dumps(metrics, ensure_ascii=False),
            data.get('meta_info', '{}')
        )
        
        cursor.execute('''
            INSERT INTO results (
                timestamp, query_id, query_text, query_category, 
                price_range, car_type,
                model_version, network_status, repetition_idx, response_text, metrics_json, meta_info
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', record)
        
        conn.commit()
        conn.close()

    def load_results_as_dataframe(self):
        """加载所有结果为 Pandas DataFrame，并展开 metrics_json"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM results", conn)
        conn.close()
        
        if df.empty:
            return df
            
        # 展开 metrics_json 列
        metrics_df = df['metrics_json'].apply(lambda x: pd.Series(json.loads(x)))
        df = pd.concat([df.drop(['metrics_json'], axis=1), metrics_df], axis=1)
        
        return df

    def clear_results(self):
        """清空结果表"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM results")
        conn.commit()
        conn.close()
