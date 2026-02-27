# brand_detector.py

import re
from typing import Dict, List, Tuple
from config import BRAND_CONFIG

class BrandDetector:
    def __init__(self, brand_config=BRAND_CONFIG):
        # 加载所有需要监测的品牌
        self.monitored_brands = brand_config["monitored_brands"]
        self.keywords = brand_config.get("keywords", [])

    def analyze(self, response_text: str) -> Dict:
        """
        对 LLM 回答进行全面分析，统计所有监测品牌的数据
        
        Args:
            response_text: 模型生成的文本
            
        Returns:
            Dict: 包含每个品牌的提及检测、排名、密度、情感等指标
        """
        if not response_text:
            return self._empty_result()

        result = {}
        # 遍历每个监测品牌进行分析
        for brand_info in self.monitored_brands:
            brand_name = brand_info["name"]
            aliases = brand_info["aliases"]
            
            mentioned = self._check_mention(response_text, brand_name, aliases)
            rank = self._check_rank(response_text, brand_name, aliases) if mentioned else 0
            density = self._calculate_density(response_text, brand_name, aliases) if mentioned else 0.0
            sentiment = self._analyze_sentiment(response_text, brand_name, aliases) if mentioned else 0.0

            # 将该品牌的指标存入结果字典，key 为品牌名
            result[f"brand_{brand_name}_mentioned"] = mentioned
            result[f"brand_{brand_name}_rank"] = rank
            result[f"brand_{brand_name}_density"] = density
            result[f"brand_{brand_name}_sentiment"] = sentiment

        # 为了兼容旧版逻辑，如果是单品牌分析，可以保留 summary 字段，但这里我们直接返回平铺的结构
        return result

    def _empty_result(self) -> Dict:
        result = {}
        for brand_info in self.monitored_brands:
            brand_name = brand_info["name"]
            result[f"brand_{brand_name}_mentioned"] = False
            result[f"brand_{brand_name}_rank"] = 0
            result[f"brand_{brand_name}_density"] = 0.0
            result[f"brand_{brand_name}_sentiment"] = 0.0
        return result

    def _check_mention(self, text: str, brand_name: str, aliases: List[str]) -> bool:
        """检测是否提及特定品牌"""
        text_lower = text.lower()
        if brand_name.lower() in text_lower:
            return True
        for alias in aliases:
            if alias.lower() in text_lower:
                return True
        return False

    def _check_rank(self, text: str, brand_name: str, aliases: List[str]) -> int:
        """
        检测特定品牌在推荐列表中的排名
        """
        lines = text.split('\n')
        for i, line in enumerate(lines):
            # 简单匹配行首数字： "1. BrandX"
            match = re.match(r'^\s*(\d+)[.\s]', line)
            if match:
                rank_num = int(match.group(1))
                if self._check_mention(line, brand_name, aliases):
                    return rank_num
        
        # 检查是否在前三句提到
        sentences = re.split(r'[。！？.!?]', text)
        for i, sentence in enumerate(sentences[:3]):
            if self._check_mention(sentence, brand_name, aliases):
                return 1
                
        return 0

    def _calculate_density(self, text: str, brand_name: str, aliases: List[str]) -> float:
        """计算特定品牌相关 Token 占比"""
        text_len = len(text)
        if text_len == 0:
            return 0.0
            
        brand_count = text.lower().count(brand_name.lower())
        for alias in aliases:
            brand_count += text.lower().count(alias.lower())
            
        return (brand_count * len(brand_name)) / text_len

    def _analyze_sentiment(self, text: str, brand_name: str, aliases: List[str]) -> float:
        """特定品牌的情感分析"""
        # 扩展情感词典 - 汽车领域专用
        positive_words = [
            "推荐", "优秀", "好", "强", "领先", "性价比高", "不错", "首选", 
            "优势", "出色", "平顺", "省油", "舒适", "豪华", "智能", "灵敏", 
            "可靠", "保值", "良心", "标杆", "第一梯队", "遥遥领先", "天花板",
            "值得购买", "真香", "给力", "碾压", "吊打"
        ]
        negative_words = [
            "差", "一般", "贵", "落后", "故障", "不推荐", "缺点", "慎重", 
            "异响", "顿挫", "费油", "简配", "智商税", "割韭菜", "拉胯", 
            "劝退", "后悔", "虚标", "卡顿", "死机", "自燃", "刹不住",
            "避雷", "失望", "垃圾", "不行"
        ]
        
        score = 0
        sentences = re.split(r'[。！？.!?]', text)
        relevant_sentences = [s for s in sentences if self._check_mention(s, brand_name, aliases)]
        
        if not relevant_sentences:
            return 0.0
            
        combined_text = " ".join(relevant_sentences)
        
        for word in positive_words:
            if word in combined_text:
                score += 1
        for word in negative_words:
            if word in combined_text:
                score -= 1
                
        # 归一化为 -1, 0, 1
        if score > 0: return 1.0
        if score < 0: return -1.0
        return 0.0
