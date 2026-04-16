#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Filtering and Selection Module for Self-Distillation

This script filters data based on metrics from 1_logp_entropy_analyse.py results.
It supports:
1. Filtering based on average KL divergence, average Logp, and average Entropy.
2. Weighted fusion of metrics.
3. Data normalization (Z-score, Min-Max).
4. Retention ratio control (e.g., top 30%).
5. Visualization of filtering results.

Usage:
    python 1_data_filter_selection.py \
        --data_path analysis_results/analysis_full_results.json \
        --output_dir filtered_data \
        --weight_logp 1.0 \
        --weight_kl 1.0 \
        --weight_entropy 0.5 \
        --retention_ratio 0.3 \
        --normalization z-score
"""

import argparse
import json
import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

class DataFilter:
    def __init__(self, data_path, weights, retention_ratio, normalization_method='z-score', output_dir='filtered_data', task_name='filtered_data'):
        self.data_path = data_path
        self.weights = weights
        self.retention_ratio = retention_ratio
        self.normalization_method = normalization_method
        self.output_dir = output_dir
        self.task_name = task_name
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

    def load_data(self):
        """Load data from JSON file."""
        logger.info(f"Loading data from {self.data_path}...")
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Convert to DataFrame for easier processing
            # Flatten metrics if necessary, but we care about avg_* fields primarily
            df = pd.DataFrame(data)
            
            # Check for required columns
            required_cols = ['avg_logp', 'avg_entropy', 'avg_forward_kl']
            for col in required_cols:
                if col not in df.columns:
                    # Fallback or error if columns missing
                    if col == 'avg_forward_kl' and 'kl_div' in df.columns:
                        df['avg_forward_kl'] = df['kl_div']
                    else:
                        raise ValueError(f"Missing required column: {col}")
            
            logger.info(f"Loaded {len(df)} samples.")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def normalize_metrics(self, df):
        """Normalize metrics using Z-score or Min-Max."""
        metrics = ['avg_logp', 'avg_entropy', 'avg_forward_kl']
        normalized_df = df.copy()
        
        stats_info = {}

        for metric in metrics:
            data = df[metric].values.astype(float) # Ensure float
            
            if self.normalization_method == 'z-score':
                mean = np.mean(data)
                std = np.std(data)
                if std == 0:
                    normalized_data = np.zeros_like(data)
                else:
                    normalized_data = (data - mean) / std
                stats_info[metric] = {'mean': mean, 'std': std}
                
            elif self.normalization_method == 'min-max':
                min_val = np.min(data)
                max_val = np.max(data)
                if max_val - min_val == 0:
                    normalized_data = np.zeros_like(data)
                else:
                    normalized_data = (data - min_val) / (max_val - min_val)
                stats_info[metric] = {'min': min_val, 'max': max_val}
            
            else:
                raise ValueError(f"Unknown normalization method: {self.normalization_method}")
            
            normalized_df[f'norm_{metric}'] = normalized_data
            
        logger.info(f"Normalization ({self.normalization_method}) complete. Stats: {stats_info}")
        return normalized_df, stats_info

    def calculate_score(self, df):
        """
        Calculate composite score.
        Score = w_logp * Norm(Logp) - w_kl * Norm(KL) - w_entropy * Norm(Entropy)
        
        Assumptions:
        - Higher Logp is better.
        - Lower KL is better (closer to teacher).
        - Lower Entropy is better (more confident).
        """
        # Retrieve weights
        w_logp = self.weights.get('logp', 1.0)
        w_kl = self.weights.get('kl', 1.0)
        w_entropy = self.weights.get('entropy', 1.0)
        
        # Calculate score
        # Note: We subtract KL and Entropy because we want to MINIMIZE them
        # (or maximize their negative value).
        # Normalization preserves order, so high KL -> high norm_KL.
        
        df['score'] = (
            w_logp * df['norm_avg_logp'] 
            - w_kl * df['norm_avg_forward_kl'] 
            - w_entropy * df['norm_avg_entropy']
        )
        
        logger.info(f"Score calculation complete. Weights: Logp={w_logp}, KL={w_kl}, Entropy={w_entropy}")
        return df

    def filter_data(self, df):
        """Filter data based on retention ratio."""
        n_total = len(df)
        n_keep = int(n_total * self.retention_ratio)
        
        if n_keep < 1:
            logger.warning("Retention ratio too low, keeping at least 1 sample.")
            n_keep = 1
            
        # Sort by score descending (higher is better)
        df_sorted = df.sort_values(by='score', ascending=False)
        
        filtered_df = df_sorted.head(n_keep)
        threshold_score = filtered_df['score'].iloc[-1]
        
        logger.info(f"Filtering complete. Kept {len(filtered_df)}/{n_total} samples ({self.retention_ratio*100}%). Threshold Score: {threshold_score:.4f}")
        
        return filtered_df, threshold_score

    def visualize(self, original_df, filtered_df, stats_info):
        """Visualize distributions of metrics before and after filtering."""
        metrics = ['avg_logp', 'avg_entropy', 'avg_forward_kl', 'score']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if metric not in original_df.columns:
                continue
                
            ax = axes[i]
            
            # Plot original distribution
            sns.histplot(original_df[metric], ax=ax, color='blue', alpha=0.3, label='Original', kde=True, stat="density")
            
            # Plot filtered distribution
            sns.histplot(filtered_df[metric], ax=ax, color='red', alpha=0.3, label='Filtered', kde=True, stat="density")
            
            ax.set_title(f'Distribution of {metric}')
            ax.legend()
            
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'filtering_distribution.png')
        plt.savefig(plot_path)
        logger.info(f"Visualization saved to {plot_path}")
        plt.close()

    def run(self):
        # 1. Load Data
        df = self.load_data()
        
        # 2. Normalize
        df_norm, stats_info = self.normalize_metrics(df)
        
        # 3. Calculate Score
        df_scored = self.calculate_score(df_norm)
        
        # 4. Filter
        filtered_df, threshold = self.filter_data(df_scored)
        
        # 5. Visualize
        self.visualize(df_scored, filtered_df, stats_info)
        
        # 6. Save Results
        # Save as JSON (list of dicts)
        output_records = filtered_df.to_dict('records')
        
        output_json_path = os.path.join(self.output_dir, f'{self.task_name}.json')
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(output_records, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Filtered data saved to {output_json_path}")
        
        # Also save a CSV summary
        output_csv_path = os.path.join(self.output_dir, f'{self.task_name}_summary.csv')
        filtered_df.to_csv(output_csv_path, index=False)
        logger.info(f"Summary CSV saved to {output_csv_path}")

        # Print summary
        print(f"\n{'='*30}")
        print(f"Task: {self.task_name}")
        print(f"Original samples: {len(df)}")
        print(f"Filtered samples: {len(filtered_df)}")
        print(f"Retention ratio: {len(filtered_df)/len(df):.2%}")
        print(f"{'='*30}\n")

def parse_args():
    parser = argparse.ArgumentParser(description="Data Filtering System")
    parser.add_argument("--data_path", type=str, required=True, help="Path to input JSON data file")
    parser.add_argument("--output_dir", type=str, default="filtered_results", help="Directory to save results")
    parser.add_argument("--task_name", type=str, default="filtered_data", help="Task name for output file naming")
    
    # Weights
    parser.add_argument("--weight_logp", type=float, default=1.0, help="Weight for Average Log Probability (higher is better)")
    parser.add_argument("--weight_kl", type=float, default=1.0, help="Weight for Average KL Divergence (lower is better)")
    parser.add_argument("--weight_entropy", type=float, default=1.0, help="Weight for Average Entropy (lower is better)")
    
    # Filtering parameters
    parser.add_argument("--retention_ratio", type=float, default=0.3, help="Ratio of data to keep (0.0 to 1.0)")
    parser.add_argument("--normalization", type=str, default="z-score", choices=["z-score", "min-max"], help="Normalization method")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    weights = {
        'logp': args.weight_logp,
        'kl': args.weight_kl,
        'entropy': args.weight_entropy
    }
    
    filter_system = DataFilter(
        data_path=args.data_path,
        weights=weights,
        retention_ratio=args.retention_ratio,
        normalization_method=args.normalization,
        output_dir=args.output_dir,
        task_name=args.task_name
    )
    
    filter_system.run()
