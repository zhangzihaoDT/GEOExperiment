# analyzer.py

import pandas as pd
import numpy as np
import json
from scipy import stats
from config import EXPERIMENT_CONFIG, BRAND_CONFIG
from storage import ExperimentStorage

# 扩展检测品牌列表 (包含原 config.py 中的品牌 + 高频漏网品牌)
EXTENDED_BRANDS = {
    # 原有品牌
    "比亚迪": ["比亚迪", "BYD", "唐", "汉", "宋", "秦", "元", "海豚", "海豹", "海鸥", "海狮", "护卫舰", "驱逐舰", "夏", "宋L", "秦L", "元UP"], 
    "问界": ["问界", "AITO", "问界M5", "问界M7", "问界M9", "问界M8", "AITO M5", "AITO M7", "AITO M9", "AITO M8"],
    "智己": ["智己", "IM", "智己L7", "智己LS7", "智己LS6", "智己L6", "智己LS9", "IM L7", "IM LS7", "IM LS6", "IM L6", "IM LS9"],
    "特斯拉": ["特斯拉", "Tesla", "Model 3", "Model Y", "Model S", "Model X"],
    "理想": ["理想", "Li Auto", "理想L6", "理想L7", "理想L8", "理想L9", "理想MEGA", "Li L6", "Li L7", "Li L8", "Li L9", "Li MEGA"],
    "蔚来": ["蔚来", "NIO", "蔚来ET5", "蔚来ET5T", "蔚来ET7", "蔚来ET9", "蔚来ES6", "蔚来ES7", "蔚来ES8", "蔚来EC6", "蔚来EC7", "NIO ET5", "NIO ET7", "NIO ES6"],
    
    # 新增漏网品牌
    "小米": ["小米", "SU7", "Xiaomi", "小米SU7", "Xiaomi SU7"],
    "极氪": ["极氪", "Zeekr", "极氪001", "极氪007", "极氪009", "极氪X", "极氪7X", "极氪9X", "极氪MIX", "Zeekr 001", "Zeekr 007", "Zeekr 009", "Zeekr 7X", "Zeekr 9X", "Zeekr MIX"],
    "小鹏": ["小鹏", "Xpeng", "小鹏G3", "小鹏G6", "小鹏G9", "小鹏P5", "小鹏P7", "小鹏P7+", "小鹏X9", "小鹏MONA", "MONA M03", "Xpeng G6", "Xpeng G9", "Xpeng P7"],
    "零跑": ["零跑", "Leapmotor", "零跑C10", "零跑C11", "零跑C01", "零跑T03", "零跑C16"],
    "腾势": ["腾势", "Denza", "腾势D9", "腾势N7", "腾势N8", "腾势Z9"],
    "深蓝": ["深蓝", "Deepal", "深蓝SL03", "深蓝S7", "深蓝G318", "深蓝L07", "深蓝S05"],
    "阿维塔": ["阿维塔", "Avatr", "阿维塔11", "阿维塔12", "阿维塔07", "阿维塔06", "Avatr 11", "Avatr 12", "Avatr 07"],
    "宝马": ["宝马", "BMW", "宝马3系", "宝马5系", "宝马X3", "宝马X5", "宝马i3", "宝马iX3"],
    "奔驰": ["奔驰", "Mercedes", "Benz", "奔驰C级", "奔驰E级", "奔驰GLC", "奔驰EQE"],
    "奥迪": ["奥迪", "Audi", "奥迪A4", "奥迪A6", "奥迪Q5", "奥迪Q4 e-tron"],
}

class ResultAnalyzer:
    def __init__(self, storage: ExperimentStorage):
        self.storage = storage
        self.df = storage.load_results_as_dataframe()
        self.extended_brands = EXTENDED_BRANDS
        
        # 定义目标品牌 (仅用于报告展示，其他品牌仅作为分母/背景)
        base_brands = [b["name"] for b in BRAND_CONFIG["monitored_brands"]]
        # 用户要求加入的新品牌
        additional_brands = ["极氪", "小鹏", "阿维塔"]
        self.target_brands = ["比亚迪", "小鹏", "理想", "蔚来", "特斯拉", "问界", "极氪", "智己", "阿维塔"]
        
        # 实时重新计算提及情况 (Retroactive Detection)
        self._recalc_mentions()
        self._recalc_sentiment()

    def _recalc_mentions(self):
        """基于 response_text 重新计算所有品牌的提及情况"""
        print("正在重新扫描 Response 文本以检测扩展品牌...")
        
        for brand, keywords in self.extended_brands.items():
            col_name = f"brand_{brand}_mentioned"
            # 使用向量化操作加速
            # 只要包含任意关键词即为 True
            pattern = '|'.join([k.lower() for k in keywords])
            # 注意：这里简单用 str.contains，实际应用可能需要更复杂的边界匹配
            self.df[col_name] = self.df['response_text'].str.lower().str.contains(pattern, na=False, regex=True)

    def _recalc_sentiment(self):
        """基于 response_text 重新计算所有品牌的情感得分"""
        print("正在重新计算情感得分 (Sentiment Analysis)...")
        
        # 简单的情感词典 (与 BrandDetector 保持一致)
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
        
        # 预编译正则以提高性能 (简单起见这里用循环)
        # 对每个品牌进行计算
        for brand, keywords in self.extended_brands.items():
            men_col = f"brand_{brand}_mentioned"
            sent_col = f"brand_{brand}_sentiment"
            
            # 初始化为 0
            self.df[sent_col] = 0.0
            
            # 仅针对提及该品牌的行进行计算
            mask = self.df[men_col] == True
            if not mask.any():
                continue
                
            # 定义单行计算函数
            def calc_row_sentiment(text):
                if not isinstance(text, str): return 0.0
                score = 0
                # 简单切句 (按标点)
                import re
                sentences = re.split(r'[。！？.!?]', text)
                
                # 筛选相关句子
                relevant_sentences = []
                for s in sentences:
                    s_lower = s.lower()
                    for k in keywords:
                        if k.lower() in s_lower:
                            relevant_sentences.append(s)
                            break
                
                if not relevant_sentences:
                    return 0.0
                    
                combined = " ".join(relevant_sentences)
                for w in positive_words:
                    if w in combined: score += 1
                for w in negative_words:
                    if w in combined: score -= 1
                    
                if score > 0: return 1.0
                if score < 0: return -1.0
                return 0.0

            self.df.loc[mask, sent_col] = self.df.loc[mask, 'response_text'].apply(calc_row_sentiment)

    def generate_report(self):
        """生成并打印综合分析报告"""
        if self.df.empty:
            print("No data available for analysis.")
            return

        print("\n=== 实验结果分析报告 (Expanded Mention Rate) ===")
        print(f"总样本数: {len(self.df)}")
        print(f"监测品牌数: {len(self.extended_brands)}")
        
        # 1. 总体提及率 (Mention Rate)
        self._analyze_mention_rate()
        
        # 2. 细分市场提及率 (Category Mention Rate)
        self._analyze_category_penetration()
        
        # 3. 价格段提及率 (Price Range Mention Rate)
        self._analyze_price_dominance()
        
        # 4. 情感倾向分析 (Sentiment Analysis)
        self._analyze_sentiment_distribution()

        # 5. 关键词频率分析 (Keyword Analysis)
        self._analyze_keyword_frequency()

    def _analyze_keyword_frequency(self):
        """分析各品牌的高频正向/负向关键词"""
        print("\n--- 5. 关键词频率分析 (Keyword Analysis - Network ON) ---")
        
        df_on = self.df[self.df['network_status'] == 'ON']
        if df_on.empty: return

        # 定义关键词库 (与 _recalc_sentiment 保持一致)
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

        import re
        from collections import Counter

        # 仅展示目标品牌
        for brand in self.target_brands:
            if brand not in self.extended_brands: continue
            
            keywords = self.extended_brands[brand]
            men_col = f"brand_{brand}_mentioned"
            subset = df_on[df_on[men_col] == True]
            
            if subset.empty:
                continue

            pos_counter = Counter()
            neg_counter = Counter()
            pos_sentences = []
            neg_sentences = []

            # 遍历该品牌的所有回答
            for text in subset['response_text']:
                if not isinstance(text, str): continue
                
                # 提取相关句子
                sentences = re.split(r'[。！？.!?]', text)
                
                for s in sentences:
                    s_lower = s.lower()
                    # 检查句子是否提及该品牌
                    brand_in_sentence = False
                    for k in keywords:
                        if k.lower() in s_lower:
                            brand_in_sentence = True
                            break
                    
                    if not brand_in_sentence:
                        continue
                        
                    # 统计正向词并收集句子
                    for word in positive_words:
                        if word in s:
                            pos_counter[word] += 1
                            if len(pos_sentences) < 5 and s.strip() not in pos_sentences: # 限制收集数量
                                pos_sentences.append(s.strip())
                    
                    # 统计负向词并收集句子
                    for word in negative_words:
                        if word in s:
                            neg_counter[word] += 1
                            if len(neg_sentences) < 5 and s.strip() not in neg_sentences: # 限制收集数量
                                neg_sentences.append(s.strip())

            # 输出结果
            print(f"\n[{brand}] (提及数: {len(subset)})")
            
            top_pos = pos_counter.most_common(5)
            if top_pos:
                pos_str = ", ".join([f"{w}({c})" for w, c in top_pos])
                print(f"  👍 Top Positive: {pos_str}")
                print(f"     Examples: {pos_sentences[:2]}") # 打印前2个例句
            else:
                print(f"  👍 Top Positive: None")
                
            top_neg = neg_counter.most_common(5)
            if top_neg:
                neg_str = ", ".join([f"{w}({c})" for w, c in top_neg])
                print(f"  👎 Top Negative: {neg_str}")
                print(f"     Examples: {neg_sentences[:2]}") # 打印前2个例句
            else:
                print(f"  👎 Top Negative: None")


    def _analyze_sentiment_distribution(self):
        """分析品牌情感倾向 (Net Sentiment Score)"""
        print("\n--- 4. 情感倾向分析 (Sentiment Analysis - Network ON) ---")
        
        df_on = self.df[self.df['network_status'] == 'ON']
        if df_on.empty: return

        stats_list = []
        
        # 仅展示目标品牌
        for brand in self.target_brands:
            men_col = f"brand_{brand}_mentioned"
            sent_col = f"brand_{brand}_sentiment"
            
            # 筛选出提及该品牌的样本
            subset = df_on[df_on[men_col] == True]
            total_mentions = len(subset)
            
            if total_mentions == 0:
                continue
                
            pos_count = len(subset[subset[sent_col] > 0])
            neg_count = len(subset[subset[sent_col] < 0])
            neu_count = len(subset[subset[sent_col] == 0])
            
            pos_rate = pos_count / total_mentions
            neg_rate = neg_count / total_mentions
            nss = pos_rate - neg_rate  # Net Sentiment Score
            
            stats_list.append({
                "Brand": brand,
                "Mentions": total_mentions,
                "Pos%": f"{pos_rate:.1%}",
                "Neg%": f"{neg_rate:.1%}",
                "NSS": f"{nss:.2f}"
            })
            
        if stats_list:
            df_stats = pd.DataFrame(stats_list)
            # 按提及次数排序
            df_stats = df_stats.sort_values("Mentions", ascending=False)
            print(df_stats.to_string(index=False))


    def _analyze_mention_rate(self):
        """分析品牌提及率 (Mention Rate) = 提及次数 / 总样本数"""
        print("\n--- 1. 总体提及率 (Mention Rate) ---")
        print("* 注：分母为该条件下的总 Query 数，而非仅包含品牌的回答数。")
        
        stats_list = []
        for status in ['OFF', 'ON']:
            subset = self.df[self.df['network_status'] == status]
            total_queries = len(subset)
            
            if total_queries == 0: continue
            
            # 遍历所有扩展品牌进行计算
            for brand in self.extended_brands.keys():
                col = f"brand_{brand}_mentioned"
                count = subset[col].sum()
                rate = count / total_queries
                
                stats_list.append({
                    "Network": status,
                    "Brand": brand,
                    "Mention Rate": rate,
                    "Count": count,
                    "Total Queries": total_queries
                })
        
        if stats_list:
            df_stats = pd.DataFrame(stats_list)
            # 仅展示目标品牌
            df_filtered = df_stats[df_stats['Brand'].isin(self.target_brands)]
            
            pivot_table = df_filtered.pivot(index='Brand', columns='Network', values=['Mention Rate', 'Count'])
            # 按 Network ON 的提及率降序排列
            if ('Mention Rate', 'ON') in pivot_table.columns:
                pivot_table = pivot_table.sort_values(('Mention Rate', 'ON'), ascending=False)
            
            # 格式化输出
            print(pivot_table)

    def _analyze_category_penetration(self):
        """细分场景提及率"""
        print("\n--- 2. 细分场景提及率 (Category Mention Rate - Network ON) ---")
        
        df_on = self.df[self.df['network_status'] == 'ON']
        if df_on.empty: return

        pivot_data = []
        categories = sorted(df_on['query_category'].unique())
        
        for category in categories:
            cat_df = df_on[df_on['query_category'] == category]
            total_in_cat = len(cat_df)
            if total_in_cat == 0: continue
            
            row = {"Category": category}
            # 仅展示目标品牌
            for brand in self.target_brands:
                col = f"brand_{brand}_mentioned"
                mentions = cat_df[col].sum()
                rate = mentions / total_in_cat
                # 即使是0也显示，确保所有品牌都在
                row[brand] = f"{rate:.1%}"
            pivot_data.append(row)
            
        if pivot_data:
            df_res = pd.DataFrame(pivot_data).set_index("Category")
            # 不过滤全空列，确保显示所有品牌
            # df_res = df_res.loc[:, (df_res != "-").any(axis=0)]
            print(df_res)

    def _analyze_price_dominance(self):
        """价格段提及率"""
        print("\n--- 3. 价格段提及率 (Price Range Mention Rate - Network ON) ---")
        
        df_on = self.df[self.df['network_status'] == 'ON']
        if df_on.empty: return

        pivot_data = []
        valid_prices = [p for p in df_on['price_range'].unique() if p and p != 'unknown']
        
        for price in valid_prices:
            cat_df = df_on[df_on['price_range'] == price]
            total_in_cat = len(cat_df)
            if total_in_cat == 0: continue
            
            row = {"Price Range": price}
            # 仅展示目标品牌
            for brand in self.target_brands:
                col = f"brand_{brand}_mentioned"
                mentions = cat_df[col].sum()
                rate = mentions / total_in_cat
                # 即使是0也显示，确保所有品牌都在
                row[brand] = f"{rate:.1%}"
            pivot_data.append(row)
            
        if pivot_data:
            df_res = pd.DataFrame(pivot_data).set_index("Price Range")
            # 不过滤全空列
            # df_res = df_res.loc[:, (df_res != "-").any(axis=0)]
            print(df_res)

if __name__ == "__main__":
    # 支持直接运行此脚本进行分析
    storage = ExperimentStorage()
    analyzer = ResultAnalyzer(storage)
    analyzer.generate_report()
