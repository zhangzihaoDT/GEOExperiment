
import sqlite3
import pandas as pd
import numpy as np
import re
import os
import sys
import json
from typing import List, Dict, Optional
import time

# --- Dependency Check & Import ---
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_similarity
    import matplotlib.pyplot as plt
    import seaborn as sns
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: Basic data science libraries not found.")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: 'sentence-transformers' not found.")

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("Warning: 'hdbscan' not found.")

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("Warning: 'umap-learn' not found.")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: 'openai' not found.")

# Try to import config from the same directory
try:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from config import MODEL_CONFIG, EXPERIMENT_CONFIG
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False
    print("Warning: 'config.py' not found or could not be imported.")

# --- Configuration ---
DB_PATH = "/Users/zihao_/Documents/github/GEO/results_sov_2000.db"
TARGET_BRANDS = ["比亚迪", "理想", "问界", "蔚来", "小鹏", "特斯拉", "极氪", "智己", "阿维塔"]
MIN_CLUSTER_SIZE = 3  # Reduced to 3 to capture very small clusters (IM/Avatr)
MIN_SAMPLES = 1       # Reduced to 1 to allow small dense groups to form clusters
NUM_CLUSTERS_KMEANS = 8 # Fallback for KMeans
OUTPUT_DIR = "semantic_analysis_output"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- LLM Client for Summarization ---
class LLMSummarizer:
    def __init__(self):
        if not (OPENAI_AVAILABLE and CONFIG_AVAILABLE):
            self.client = None
            return
            
        api_key = MODEL_CONFIG["api_keys"].get("deepseek-chat")
        base_url = MODEL_CONFIG["base_urls"].get("deepseek-chat")
        
        if api_key and base_url:
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = None
            print("Warning: DeepSeek API config missing.")

    def summarize_cluster(self, sentences: List[str]) -> str:
        """Use LLM to generate a short label for a cluster of sentences."""
        if not self.client:
            return "LLM Unavailable"
        
        # Take a sample if too many sentences to save tokens
        sample_size = min(len(sentences), 20)
        sample_text = "\n".join(sentences[:sample_size]) if len(sentences) > 20 else "\n".join(sentences)
        
        prompt = f"""
        请阅读以下用户关于汽车品牌的评论观点，并用8个字以内概括这些观点的核心共性问题或主题。
        直接输出标签，不要包含“核心观点是”等废话。
        
        用户评论样本：
        {sample_text}
        """
        
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=20
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM Summarization failed: {e}")
            return "LLM Error"

# --- Core Functions ---

def get_data_from_db(db_path):
    if not os.path.exists(db_path):
        print(f"Error: Database not found at {db_path}")
        return pd.DataFrame()
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT id, response_text FROM results", conn)
    conn.close()
    return df

def split_sentences(text):
    """Improved sentence splitting based on the plan."""
    if not isinstance(text, str):
        return []
    # Split by Chinese and English punctuation
    sentences = re.split(r'[。！？!?\n]', text)
    # Filter short sentences and clean up
    return [s.strip() for s in sentences if len(s.strip()) > 5]

def detect_brands(sentence, brands):
    return [b for b in brands if b in sentence]

def get_embeddings(sentences):
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        print("Loading SentenceTransformer (paraphrase-multilingual-MiniLM-L12-v2)...")
        # You can swap this for 'moka-ai/m3e-base' if downloaded
        try:
            model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            embeddings = model.encode(sentences, show_progress_bar=True)
            return embeddings, "sentence_transformer"
        except Exception as e:
            print(f"Error: {e}")
    
    if SKLEARN_AVAILABLE:
        print("Fallback to TF-IDF...")
        vectorizer = TfidfVectorizer(max_features=1000)
        embeddings = vectorizer.fit_transform(sentences).toarray()
        return embeddings, "tfidf"
    
    return None, None

def perform_clustering(embeddings, method="hdbscan"):
    if method == "hdbscan" and HDBSCAN_AVAILABLE:
        print(f"Clustering with HDBSCAN (min_cluster_size={MIN_CLUSTER_SIZE}, min_samples={MIN_SAMPLES})...")
        clusterer = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES)
        labels = clusterer.fit_predict(embeddings)
        
        # Calculate noise ratio
        noise_ratio = (labels == -1).sum() / len(labels)
        print(f"Noise Ratio: {noise_ratio:.1%}")
        
        return labels
    else:
        print(f"Clustering with KMeans (k={NUM_CLUSTERS_KMEANS})...")
        if not SKLEARN_AVAILABLE:
            return None
        kmeans = KMeans(n_clusters=NUM_CLUSTERS_KMEANS, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        return labels

def get_representative_sentence(df, cluster_id, embeddings):
    """Method 2: Find sentence closest to cluster center."""
    cluster_mask = df["cluster"] == cluster_id
    if not cluster_mask.any():
        return ""
    
    cluster_emb = embeddings[cluster_mask]
    center = cluster_emb.mean(axis=0)
    
    # Cosine similarity
    norm_cluster_emb = np.linalg.norm(cluster_emb, axis=1)[:, np.newaxis]
    norm_cluster_emb[norm_cluster_emb == 0] = 1e-10
    normalized_emb = cluster_emb / norm_cluster_emb
    
    norm_center = np.linalg.norm(center)
    if norm_center == 0: norm_center = 1e-10
    normalized_center = center / norm_center
    
    sims = np.dot(normalized_emb, normalized_center)
    idx = np.argmax(sims)
    
    return df[cluster_mask].iloc[idx]["sentences"]

def main():
    if not SKLEARN_AVAILABLE or not pd:
        print("Critical dependencies missing.")
        return

    # 1. Load & Preprocess
    print("--- Step 1: Loading Data ---")
    df = get_data_from_db(DB_PATH)
    if df.empty: return
    
    print("--- Step 2: Splitting Sentences ---")
    df["sentences"] = df["response_text"].apply(split_sentences)
    df_sent = df.explode("sentences").reset_index(drop=True).dropna(subset=["sentences"])
    
    print("--- Step 3: Brand Detection ---")
    df_sent["brand_list"] = df_sent["sentences"].apply(lambda s: detect_brands(s, TARGET_BRANDS))
    df_brand_sent = df_sent[df_sent["brand_list"].map(len) > 0].copy()
    print(f"Analyzable Sentences: {len(df_brand_sent)}")

    if len(df_brand_sent) < 50:
        print("Not enough data.")
        return

    # 2. Embeddings
    print("--- Step 4: Generating Embeddings ---")
    sentences = df_brand_sent["sentences"].tolist()
    embeddings, emb_method = get_embeddings(sentences)
    if embeddings is None: return

    # 3. Clustering
    print("--- Step 5: Clustering ---")
    # Prefer HDBSCAN if available and using dense embeddings
    method = "hdbscan" if HDBSCAN_AVAILABLE and emb_method == "sentence_transformer" else "kmeans"
    df_brand_sent["cluster"] = perform_clustering(embeddings, method)
    
    # Filter noise (-1 in HDBSCAN)
    df_clustered = df_brand_sent[df_brand_sent["cluster"] != -1].copy()
    unique_clusters = sorted(df_clustered["cluster"].unique())
    print(f"Found {len(unique_clusters)} clusters (excluding noise).")

    # 4. Label Generation
    print("--- Step 6: Generating Labels ---")
    summarizer = LLMSummarizer()
    cluster_labels = {}
    
    for cid in unique_clusters:
        cluster_sentences = df_clustered[df_clustered["cluster"] == cid]["sentences"].tolist()
        
        # Strategy: Try LLM first, fallback to Representative Sentence
        label = "Unknown"
        if summarizer.client:
            print(f"Summarizing Cluster {cid} with LLM...")
            label = summarizer.summarize_cluster(cluster_sentences)
            # If LLM fails or returns error, fallback
            if "Error" in label or "Unavailable" in label:
                rep = get_representative_sentence(df_clustered, cid, embeddings)
                label = rep[:15] + "..."
        else:
            rep = get_representative_sentence(df_clustered, cid, embeddings)
            label = rep[:15] + "..." # Truncate for display
            
        cluster_labels[cid] = label
        print(f"Cluster {cid}: {label} (Size: {len(cluster_sentences)})")

    df_clustered["theme"] = df_clustered["cluster"].map(cluster_labels)

    # 5. Matrices & Stats
    print("--- Step 7: Generating Outputs ---")
    
    # Explode brands for cross-tabulation
    df_final = df_clustered.explode("brand_list").reset_index(drop=True)
    
    # Brand x Theme Matrix
    matrix = pd.crosstab(df_final["brand_list"], df_final["theme"])
    matrix.to_csv(f"{OUTPUT_DIR}/brand_theme_matrix.csv")
    print("Saved brand_theme_matrix.csv")

    # Brand-Theme Frequency Stats (Step 5)
    print("--- Generating Brand-Theme Frequency Stats ---")
    # Group by Brand and Theme, count occurrences
    stats = df_final.groupby(["brand_list", "theme"]).size().reset_index(name="count")
    
    # Calculate percentage per brand
    brand_totals = df_final.groupby("brand_list").size().reset_index(name="total_count")
    
    # Ensure all target brands are present in brand_totals, even if 0
    # Create a DataFrame with all target brands
    all_brands_df = pd.DataFrame({"brand_list": TARGET_BRANDS})
    brand_totals = all_brands_df.merge(brand_totals, on="brand_list", how="left").fillna(0)
    
    # If a brand has 0 total count, we still want it in the output list but maybe with "No Data" theme
    # or just ensure the merge happens correctly for existing stats
    
    stats = stats.merge(brand_totals, on="brand_list")
    
    # Calculate percentage (handle division by zero)
    stats["percentage"] = stats.apply(
        lambda row: f"{(row['count'] / row['total_count'] * 100):.1f}%" if row['total_count'] > 0 else "0.0%", 
        axis=1
    )
    
    # Check for brands that are missing from stats entirely
    existing_brands = stats["brand_list"].unique()
    missing_brands = [b for b in TARGET_BRANDS if b not in existing_brands]
    
    if missing_brands:
        print(f"Adding missing brands with placeholder data: {missing_brands}")
        missing_rows = []
        for b in missing_brands:
            missing_rows.append({
                "brand_list": b,
                "theme": "暂无足够数据",
                "count": 0,
                "total_count": 0,
                "percentage": "0.0%"
            })
        if missing_rows:
            stats = pd.concat([stats, pd.DataFrame(missing_rows)], ignore_index=True)

    # Sort by count descending
    stats = stats.sort_values(by=["brand_list", "count"], ascending=[True, False])
    
    # Select and rename columns
    output_stats = stats[["brand_list", "theme", "count", "percentage"]]
    output_stats.columns = ["Brand", "Theme", "Count", "Percentage"]
    
    stats_csv = f"{OUTPUT_DIR}/brand_theme_stats.csv"
    output_stats.to_csv(stats_csv, index=False)
    print(f"Saved brand_theme_stats.csv:\n{output_stats.head(10)}")

    # 6. Visualization
    # Word Clouds per Brand
    try:
        from wordcloud import WordCloud
        print("--- Generating Word Clouds per Brand ---")
        
        # Use a font that supports Chinese
        # Common paths on macOS
        font_path = "/System/Library/Fonts/PingFang.ttc"
        if not os.path.exists(font_path):
            font_path = "/System/Library/Fonts/STHeiti Light.ttc"
        if not os.path.exists(font_path):
            # Fallback for other systems or if not found
            font_path = None
            print("Warning: Chinese font not found, word clouds might not display Chinese characters correctly.")

        unique_brands = output_stats["Brand"].unique()
        
        for brand in unique_brands:
            brand_data = output_stats[output_stats["Brand"] == brand]
            # Create a dictionary of Theme: Count
            frequencies = dict(zip(brand_data["Theme"], brand_data["Count"]))
            
            if not frequencies:
                continue
                
            wc = WordCloud(
                font_path=font_path,
                width=800,
                height=400,
                background_color='white',
                max_words=20
            ).generate_from_frequencies(frequencies)
            
            plt.figure(figsize=(10, 5))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis("off")
            plt.title(f"{brand} Semantic Themes")
            
            safe_brand_name = re.sub(r'[^\w\s-]', '', brand) # Clean filename
            wc_path = f"{OUTPUT_DIR}/wordcloud_{safe_brand_name}.png"
            plt.savefig(wc_path)
            plt.close()
            print(f"Saved {wc_path}")
            
    except ImportError:
        print("WordCloud library not installed. Skipping word cloud generation. (pip install wordcloud)")
    except Exception as e:
        print(f"WordCloud error: {e}")

    # UMAP Projection
    if UMAP_AVAILABLE and emb_method == "sentence_transformer":
        try:
            print("Generating UMAP projection...")
            
            # --- Font Setup for Matplotlib ---
            import matplotlib.font_manager as fm
            # plt is already imported globally
            
            # Robust Font Detection for Chinese
            system_fonts = fm.findSystemFonts()
            font_path = None
            
            # Priority list for macOS/Linux/Windows
            target_fonts = ["PingFang.ttc", "Heiti.ttc", "STHeiti", "SimHei", "Microsoft YaHei", "Arial Unicode MS"]
            
            # 1. Check specific macOS paths first (most reliable for this user)
            macos_paths = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc"]
            for path in macos_paths:
                if os.path.exists(path):
                    font_path = path
                    break
            
            # 2. Search system fonts by name if not found
            if not font_path:
                for target in target_fonts:
                    for sys_font in system_fonts:
                        if target.lower() in sys_font.lower():
                            font_path = sys_font
                            break
                    if font_path: break
            
            if font_path:
                print(f"Using font: {font_path}")
                font_prop = fm.FontProperties(fname=font_path)
                plt.rcParams['font.family'] = font_prop.get_name()
            else:
                print("Warning: No suitable Chinese font found. Glyphs may be missing.")
                plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'sans-serif']
                
            plt.rcParams['axes.unicode_minus'] = False

            # --- Data Prep ---
            # Ensure we only use embeddings that correspond to clustered rows
            mask_kept = df_brand_sent["cluster"] != -1
            clustered_embeddings = embeddings[mask_kept.values]
            
            # UMAP Fit
            # n_neighbors=15 is standard, but 30 might preserve more global structure for "accuracy"
            reducer = umap.UMAP(n_neighbors=20, min_dist=0.1, metric='cosine', random_state=42)
            embedding_2d = reducer.fit_transform(clustered_embeddings)
            
            # --- Combined Plot (2 Subplots) ---
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
            
            # --- Subplot 1: By Theme (Top 15) ---
            top_themes = df_clustered['theme'].value_counts().nlargest(15).index.tolist()
            
            # Plot "Others" first (grey background)
            other_mask = ~df_clustered['theme'].isin(top_themes)
            if other_mask.any():
                ax1.scatter(
                    embedding_2d[other_mask.values, 0],
                    embedding_2d[other_mask.values, 1],
                    c='#e0e0e0', # Light grey
                    label='Other Themes',
                    s=10,
                    alpha=0.3,
                    edgecolors='none'
                )
            
            # Plot Top 15 (Distinct Colors)
            # Use 'tab20' which has 20 distinct colors
            palette = plt.get_cmap("tab20")
            
            for i, theme in enumerate(top_themes):
                mask = (df_clustered['theme'] == theme).values
                # Get color from colormap
                color = palette(i / 20) # tab20 has 20 colors
                
                ax1.scatter(
                    embedding_2d[mask, 0],
                    embedding_2d[mask, 1],
                    color=color,
                    label=f"{theme}",
                    s=20,
                    alpha=0.8,
                    edgecolors='none'
                )
                
                # Annotate centroid of theme
                centroid = embedding_2d[mask].mean(axis=0)
                ax1.annotate(
                    theme, 
                    centroid,
                    fontsize=9, 
                    fontweight='bold',
                    fontproperties=font_prop if font_path else None,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
                )
            
            ax1.set_title("Semantic Clusters (Top 15 Themes)", fontsize=16, fontproperties=font_prop if font_path else None)
            ax1.legend(loc='upper left', bbox_to_anchor=(0, 1), markerscale=2, fontsize='small', frameon=True, prop=font_prop if font_path else None)
            ax1.axis('off')
            
            # --- Subplot 2: By Brand ---
            # Use primary brand (first one detected)
            df_clustered['primary_brand'] = df_clustered['brand_list'].apply(lambda x: x[0] if len(x) > 0 else 'Unknown')
            unique_brands = sorted(df_clustered['primary_brand'].unique())
            
            # Use 'tab10' or 'Set1' for brands (high contrast)
            palette_brands = plt.get_cmap("tab10")
            
            for i, brand in enumerate(unique_brands):
                mask = (df_clustered['primary_brand'] == brand).values
                color = palette_brands(i % 10)
                
                ax2.scatter(
                    embedding_2d[mask, 0],
                    embedding_2d[mask, 1],
                    color=color,
                    label=brand,
                    s=15,
                    alpha=0.7,
                    edgecolors='none'
                )
                
                # Annotate brand centroid
                centroid = embedding_2d[mask].mean(axis=0)
                ax2.annotate(
                    brand, 
                    centroid,
                    fontsize=12, 
                    fontweight='bold',
                    fontproperties=font_prop if font_path else None,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8)
                )

            ax2.set_title("Brand Distribution in Semantic Space", fontsize=16, fontproperties=font_prop if font_path else None)
            ax2.legend(loc='upper left', bbox_to_anchor=(0, 1), markerscale=2, frameon=True, prop=font_prop if font_path else None)
            ax2.axis('off')
            
            plt.tight_layout()
            
            # Save to the specific requested path
            output_path = f"{OUTPUT_DIR}/umap_projection.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved combined visualization to {output_path}")
            plt.close()
            
        except Exception as e:
            print(f"UMAP error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
