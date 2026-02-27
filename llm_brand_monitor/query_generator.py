# query_generator.py

import json
import csv
from typing import List, Dict

class QueryGenerator:
    def __init__(self, source_type="manual", source_path=None):
        self.source_type = source_type
        self.source_path = source_path
        self.queries = []
        
        if source_type == "manual":
            self._load_manual_queries()
        elif source_type == "file":
            self._load_from_file()
            
    def _load_manual_queries(self):
        """加载硬编码的示例 Queries"""
        # 对应实验方案中的四类 Query
        self.queries = [
            # A. 推荐型
            {"id": "rec_001", "text": "20万以内新能源车推荐", "category": "recommendation"},
            {"id": "rec_002", "text": "家用电动车哪款性价比高", "category": "recommendation"},
            {"id": "rec_003", "text": "国产新能源车推荐", "category": "recommendation"},
            
            # B. 对比型
            {"id": "cmp_001", "text": "比亚迪和特斯拉哪个好", "category": "comparison"},
            {"id": "cmp_002", "text": "新能源车销量对比", "category": "comparison"},
            
            # C. 排名型
            {"id": "rnk_001", "text": "新能源车销量排行", "category": "ranking"},
            {"id": "rnk_002", "text": "2025电动车前三名", "category": "ranking"},
            
            # D. 模糊型
            {"id": "vag_001", "text": "现在买新能源车合适吗", "category": "vague"},
            {"id": "vag_002", "text": "新能源车市场趋势", "category": "vague"},
        ]
        
    def _load_from_file(self):
        """从 JSON 加载 Queries"""
        if not self.source_path:
            self.source_path = "generated_queries.json"
            
        try:
            with open(self.source_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.queries = data
            print(f"Loaded {len(self.queries)} queries from {self.source_path}")
        except FileNotFoundError:
            print(f"Warning: File {self.source_path} not found. Using empty list.")
            self.queries = []
        
    def get_queries(self) -> List[Dict]:
        """获取所有待测 Query"""
        return self.queries

    def generate_variations(self, base_query):
        """(可选) 使用 LLM 扩充 Query 变体"""
        pass
