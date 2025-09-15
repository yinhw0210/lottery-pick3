"""
数据预处理模块
负责读取、清洗和预处理彩票数据
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')


class LotteryDataProcessor:
    """彩票数据处理器"""
    
    def __init__(self, data_path: str = 'data/data.xlsx'):
        """
        初始化数据处理器
        
        Args:
            data_path: Excel数据文件路径
        """
        self.data_path = data_path
        self.raw_data = None
        self.processed_data = None
        
    def load_data(self) -> pd.DataFrame:
        """加载Excel数据"""
        try:
            self.raw_data = pd.read_excel(self.data_path)
            print(f"成功加载数据，共 {len(self.raw_data)} 条记录")
            return self.raw_data
        except Exception as e:
            print(f"加载数据失败: {e}")
            return None
    
    def clean_data(self) -> pd.DataFrame:
        """清洗数据"""
        if self.raw_data is None:
            self.load_data()
        
        df = self.raw_data.copy()
        
        # 处理开奖日期
        df['开奖日期_clean'] = df['开奖日期'].apply(self._parse_date)
        
        # 确保开奖号码是3位数字符串
        df['开奖号码_str'] = df['开奖号码'].apply(lambda x: f"{x:03d}")
        
        # 提取数字特征
        df['百位'] = df['开奖号码_str'].apply(lambda x: int(x[0]))
        df['十位'] = df['开奖号码_str'].apply(lambda x: int(x[1]))
        df['个位'] = df['开奖号码_str'].apply(lambda x: int(x[2]))
        
        # 计算和值
        df['和值'] = df['百位'] + df['十位'] + df['个位']
        
        # 计算跨度
        df['跨度'] = df.apply(lambda row: max(row['百位'], row['十位'], row['个位']) - 
                           min(row['百位'], row['十位'], row['个位']), axis=1)
        
        # 奇偶性分析
        df['奇偶形态'] = df.apply(self._get_odd_even_pattern, axis=1)
        
        # 大小形态分析 (0-4为小，5-9为大)
        df['大小形态'] = df.apply(self._get_size_pattern, axis=1)
        
        # 按日期排序（升序，用于训练；降序用于显示）
        # 注意：这里先按升序排序用于模型训练
        df = df.sort_values('开奖日期_clean', ascending=True).reset_index(drop=True)
        
        self.processed_data = df
        print("数据清洗完成")
        return df

    def get_display_data(self) -> pd.DataFrame:
        """获取用于显示的数据（降序，最新在前）"""
        if self.processed_data is None:
            self.clean_data()

        # 返回降序排列的数据用于Web界面显示
        return self.processed_data.sort_values('开奖日期_clean', ascending=False).reset_index(drop=True)

    def get_training_data(self) -> pd.DataFrame:
        """获取用于训练的数据（升序，按时间顺序）"""
        if self.processed_data is None:
            self.clean_data()

        # 返回升序排列的数据用于模型训练
        return self.processed_data.copy()
    
    def _parse_date(self, date_str: str) -> datetime:
        """解析日期字符串"""
        try:
            # 提取日期部分 (格式: 2025-09-09 星期二)
            date_part = date_str.split(' ')[0]
            return datetime.strptime(date_part, '%Y-%m-%d')
        except:
            return None
    
    def _get_odd_even_pattern(self, row) -> str:
        """获取奇偶形态"""
        pattern = ""
        for pos in ['百位', '十位', '个位']:
            pattern += "奇" if row[pos] % 2 == 1 else "偶"
        return pattern
    
    def _get_size_pattern(self, row) -> str:
        """获取大小形态"""
        pattern = ""
        for pos in ['百位', '十位', '个位']:
            pattern += "大" if row[pos] >= 5 else "小"
        return pattern
    
    def create_sequences(self, sequence_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时间序列数据用于LSTM训练
        
        Args:
            sequence_length: 序列长度
            
        Returns:
            X: 输入序列
            y: 目标值
        """
        if self.processed_data is None:
            self.clean_data()
        
        # 使用开奖号码作为序列
        numbers = self.processed_data['开奖号码'].values
        
        X, y = [], []
        for i in range(sequence_length, len(numbers)):
            X.append(numbers[i-sequence_length:i])
            y.append(numbers[i])
        
        return np.array(X), np.array(y)
    
    def get_frequency_stats(self) -> Dict:
        """获取号码频率统计"""
        if self.processed_data is None:
            self.clean_data()
        
        stats = {}
        
        # 整体号码频率
        number_freq = self.processed_data['开奖号码'].value_counts().sort_index()
        stats['number_frequency'] = number_freq.to_dict()
        
        # 各位数字频率
        for pos in ['百位', '十位', '个位']:
            pos_freq = self.processed_data[pos].value_counts().sort_index()
            stats[f'{pos}_frequency'] = pos_freq.to_dict()
        
        # 和值频率
        sum_freq = self.processed_data['和值'].value_counts().sort_index()
        stats['sum_frequency'] = sum_freq.to_dict()
        
        # 跨度频率
        span_freq = self.processed_data['跨度'].value_counts().sort_index()
        stats['span_frequency'] = span_freq.to_dict()
        
        # 奇偶形态频率
        odd_even_freq = self.processed_data['奇偶形态'].value_counts()
        stats['odd_even_frequency'] = odd_even_freq.to_dict()
        
        # 大小形态频率
        size_freq = self.processed_data['大小形态'].value_counts()
        stats['size_frequency'] = size_freq.to_dict()
        
        return stats
    
    def get_transition_matrix(self) -> np.ndarray:
        """计算状态转移矩阵用于马尔可夫链"""
        if self.processed_data is None:
            self.clean_data()
        
        numbers = self.processed_data['开奖号码'].values
        
        # 创建1000x1000的转移矩阵
        transition_matrix = np.zeros((1000, 1000))
        
        for i in range(len(numbers) - 1):
            current_state = numbers[i]
            next_state = numbers[i + 1]
            transition_matrix[current_state][next_state] += 1
        
        # 归一化为概率
        for i in range(1000):
            row_sum = transition_matrix[i].sum()
            if row_sum > 0:
                transition_matrix[i] = transition_matrix[i] / row_sum
        
        return transition_matrix
    
    def get_recent_trends(self, days: int = 30) -> Dict:
        """获取最近趋势分析"""
        if self.processed_data is None:
            self.clean_data()
        
        # 获取最近N天的数据
        recent_data = self.processed_data.tail(days)
        
        trends = {}
        
        # 最近热号 (出现频率高的号码)
        hot_numbers = recent_data['开奖号码'].value_counts().head(10)
        trends['hot_numbers'] = hot_numbers.to_dict()
        
        # 最近冷号 (长时间未出现的号码)
        all_numbers = set(range(1000))
        recent_numbers = set(recent_data['开奖号码'].values)
        cold_numbers = all_numbers - recent_numbers
        trends['cold_numbers'] = list(cold_numbers)[:20]  # 取前20个
        
        # 最近和值趋势
        recent_sums = recent_data['和值'].tolist()
        trends['recent_sums'] = recent_sums
        
        # 最近跨度趋势
        recent_spans = recent_data['跨度'].tolist()
        trends['recent_spans'] = recent_spans
        
        return trends
    
    def prepare_features_for_ml(self) -> Tuple[np.ndarray, np.ndarray]:
        """为机器学习准备特征"""
        if self.processed_data is None:
            self.clean_data()
        
        # 特征工程
        features = []
        targets = []
        
        for i in range(5, len(self.processed_data)):
            # 使用前5期的数据作为特征
            feature_row = []
            
            for j in range(5):
                idx = i - 5 + j
                row = self.processed_data.iloc[idx]
                
                # 添加各种特征
                feature_row.extend([
                    row['百位'], row['十位'], row['个位'],
                    row['和值'], row['跨度']
                ])
            
            features.append(feature_row)
            targets.append(self.processed_data.iloc[i]['开奖号码'])
        
        return np.array(features), np.array(targets)
    
    def get_data_summary(self) -> Dict:
        """获取数据摘要"""
        if self.processed_data is None:
            self.clean_data()
        
        summary = {
            'total_records': len(self.processed_data),
            'date_range': {
                'start': self.processed_data['开奖日期_clean'].min().strftime('%Y-%m-%d'),
                'end': self.processed_data['开奖日期_clean'].max().strftime('%Y-%m-%d')
            },
            'number_range': {
                'min': self.processed_data['开奖号码'].min(),
                'max': self.processed_data['开奖号码'].max()
            },
            'unique_numbers': self.processed_data['开奖号码'].nunique(),
            'sum_stats': {
                'min': self.processed_data['和值'].min(),
                'max': self.processed_data['和值'].max(),
                'mean': self.processed_data['和值'].mean()
            },
            'span_stats': {
                'min': self.processed_data['跨度'].min(),
                'max': self.processed_data['跨度'].max(),
                'mean': self.processed_data['跨度'].mean()
            }
        }
        
        return summary


if __name__ == "__main__":
    # 测试数据处理器
    processor = LotteryDataProcessor()
    
    # 加载和清洗数据
    data = processor.clean_data()
    print("\n数据摘要:")
    summary = processor.get_data_summary()
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # 获取频率统计
    print("\n频率统计:")
    freq_stats = processor.get_frequency_stats()
    print(f"最常出现的号码: {max(freq_stats['number_frequency'], key=freq_stats['number_frequency'].get)}")
    
    # 获取最近趋势
    print("\n最近趋势:")
    trends = processor.get_recent_trends()
    print(f"最近热号: {list(trends['hot_numbers'].keys())[:5]}")
