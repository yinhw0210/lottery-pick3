"""
频率统计分析模型
基于历史频率和统计规律预测彩票号码
"""

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from typing import List, Tuple, Dict
import joblib
import os
from datetime import datetime, timedelta


class FrequencyLotteryPredictor:
    """基于频率统计的彩票预测器"""
    
    def __init__(self, recent_weight: float = 0.3):
        """
        初始化频率预测器
        
        Args:
            recent_weight: 近期数据的权重
        """
        self.recent_weight = recent_weight
        self.number_freq = {}
        self.position_freq = {}  # 各位数字频率
        self.sum_freq = {}       # 和值频率
        self.span_freq = {}      # 跨度频率
        self.pattern_freq = {}   # 形态频率
        self.transition_freq = {}  # 转移频率
        self.is_trained = False
        
    def train(self, data: pd.DataFrame) -> Dict:
        """
        训练频率模型
        
        Args:
            data: 包含历史开奖数据的DataFrame
            
        Returns:
            训练统计信息
        """
        print("开始训练频率统计模型...")
        
        # 整体号码频率
        self.number_freq = data['开奖号码'].value_counts().to_dict()
        
        # 各位数字频率
        self.position_freq = {
            '百位': data['百位'].value_counts().to_dict(),
            '十位': data['十位'].value_counts().to_dict(),
            '个位': data['个位'].value_counts().to_dict()
        }
        
        # 和值频率
        self.sum_freq = data['和值'].value_counts().to_dict()
        
        # 跨度频率
        self.span_freq = data['跨度'].value_counts().to_dict()
        
        # 形态频率
        self.pattern_freq = {
            '奇偶': data['奇偶形态'].value_counts().to_dict(),
            '大小': data['大小形态'].value_counts().to_dict()
        }
        
        # 计算转移频率（相邻期号码关系）
        self._calculate_transition_frequency(data)
        
        self.is_trained = True
        
        # 返回统计信息
        stats = {
            'total_records': len(data),
            'unique_numbers': len(self.number_freq),
            'most_frequent_number': max(self.number_freq, key=self.number_freq.get),
            'least_frequent_number': min(self.number_freq, key=self.number_freq.get),
            'avg_frequency': np.mean(list(self.number_freq.values()))
        }
        
        print("频率统计模型训练完成")
        return stats
    
    def _calculate_transition_frequency(self, data: pd.DataFrame):
        """计算号码转移频率"""
        numbers = data['开奖号码'].values
        self.transition_freq = defaultdict(lambda: defaultdict(int))
        
        for i in range(len(numbers) - 1):
            current = numbers[i]
            next_num = numbers[i + 1]
            self.transition_freq[current][next_num] += 1
    
    def get_hot_cold_numbers(self, recent_days: int = 30) -> Dict:
        """
        获取热号和冷号
        
        Args:
            recent_days: 最近天数
            
        Returns:
            热号和冷号信息
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 按频率排序
        sorted_freq = sorted(self.number_freq.items(), key=lambda x: x[1], reverse=True)
        
        total_numbers = len(self.number_freq)
        hot_threshold = int(total_numbers * 0.2)  # 前20%为热号
        cold_threshold = int(total_numbers * 0.8)  # 后20%为冷号
        
        hot_numbers = [num for num, freq in sorted_freq[:hot_threshold]]
        cold_numbers = [num for num, freq in sorted_freq[cold_threshold:]]
        
        return {
            'hot_numbers': hot_numbers,
            'cold_numbers': cold_numbers,
            'hot_frequencies': {num: self.number_freq[num] for num in hot_numbers},
            'cold_frequencies': {num: self.number_freq[num] for num in cold_numbers}
        }
    
    def predict_by_frequency(self, num_predictions: int = 5) -> List[Tuple[int, float]]:
        """
        基于历史频率预测
        
        Args:
            num_predictions: 预测数量
            
        Returns:
            (号码, 概率) 的列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 计算概率
        total_count = sum(self.number_freq.values())
        probabilities = []
        
        for number, count in self.number_freq.items():
            prob = count / total_count
            probabilities.append((number, prob))
        
        # 按概率排序
        probabilities.sort(key=lambda x: x[1], reverse=True)
        
        return probabilities[:num_predictions]
    
    def predict_by_position(self) -> Dict:
        """基于各位数字频率预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = {}
        
        for position in ['百位', '十位', '个位']:
            pos_freq = self.position_freq[position]
            total_count = sum(pos_freq.values())
            
            # 计算概率并排序
            pos_probs = []
            for digit, count in pos_freq.items():
                prob = count / total_count
                pos_probs.append((digit, prob))
            
            pos_probs.sort(key=lambda x: x[1], reverse=True)
            predictions[position] = pos_probs[:3]  # 取前3个
        
        return predictions
    
    def predict_by_sum_span(self) -> Dict:
        """基于和值和跨度预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        # 和值预测
        sum_total = sum(self.sum_freq.values())
        sum_probs = []
        for sum_val, count in self.sum_freq.items():
            prob = count / sum_total
            sum_probs.append((sum_val, prob))
        sum_probs.sort(key=lambda x: x[1], reverse=True)
        
        # 跨度预测
        span_total = sum(self.span_freq.values())
        span_probs = []
        for span_val, count in self.span_freq.items():
            prob = count / span_total
            span_probs.append((span_val, prob))
        span_probs.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'sum_predictions': sum_probs[:5],
            'span_predictions': span_probs[:5]
        }
    
    def predict_by_pattern(self) -> Dict:
        """基于形态预测"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = {}
        
        for pattern_type in ['奇偶', '大小']:
            pattern_freq = self.pattern_freq[pattern_type]
            total_count = sum(pattern_freq.values())
            
            pattern_probs = []
            for pattern, count in pattern_freq.items():
                prob = count / total_count
                pattern_probs.append((pattern, prob))
            
            pattern_probs.sort(key=lambda x: x[1], reverse=True)
            predictions[f'{pattern_type}_patterns'] = pattern_probs
        
        return predictions
    
    def predict_by_transition(self, last_number: int, num_predictions: int = 5) -> List[Tuple[int, float]]:
        """
        基于转移概率预测
        
        Args:
            last_number: 上一期开奖号码
            num_predictions: 预测数量
            
        Returns:
            (号码, 概率) 的列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if last_number not in self.transition_freq:
            # 如果没有转移记录，返回整体频率预测
            return self.predict_by_frequency(num_predictions)
        
        transitions = self.transition_freq[last_number]
        total_transitions = sum(transitions.values())
        
        if total_transitions == 0:
            return self.predict_by_frequency(num_predictions)
        
        # 计算转移概率
        transition_probs = []
        for next_number, count in transitions.items():
            prob = count / total_transitions
            transition_probs.append((next_number, prob))
        
        # 按概率排序
        transition_probs.sort(key=lambda x: x[1], reverse=True)
        
        return transition_probs[:num_predictions]
    
    def generate_numbers_by_constraints(self, sum_range: Tuple[int, int] = None,
                                      span_range: Tuple[int, int] = None,
                                      pattern: str = None,
                                      num_numbers: int = 5) -> List[int]:
        """
        根据约束条件生成号码
        
        Args:
            sum_range: 和值范围
            span_range: 跨度范围
            pattern: 奇偶或大小形态
            num_numbers: 生成数量
            
        Returns:
            符合条件的号码列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        candidates = []
        
        # 遍历所有可能的号码
        for num in range(1000):
            num_str = f"{num:03d}"
            digits = [int(d) for d in num_str]
            
            # 检查和值约束
            if sum_range:
                num_sum = sum(digits)
                if not (sum_range[0] <= num_sum <= sum_range[1]):
                    continue
            
            # 检查跨度约束
            if span_range:
                num_span = max(digits) - min(digits)
                if not (span_range[0] <= num_span <= span_range[1]):
                    continue
            
            # 检查形态约束
            if pattern:
                if pattern in ['奇奇奇', '奇奇偶', '奇偶奇', '偶奇奇', '偶偶奇', '偶奇偶', '奇偶偶', '偶偶偶']:
                    actual_pattern = ''.join(['奇' if d % 2 == 1 else '偶' for d in digits])
                    if actual_pattern != pattern:
                        continue
                elif pattern in ['大大大', '大大小', '大小大', '小大大', '小小大', '小大小', '大小小', '小小小']:
                    actual_pattern = ''.join(['大' if d >= 5 else '小' for d in digits])
                    if actual_pattern != pattern:
                        continue
            
            # 获取该号码的历史频率作为权重
            freq = self.number_freq.get(num, 0)
            candidates.append((num, freq))
        
        # 按频率排序并返回
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [num for num, freq in candidates[:num_numbers]]
    
    def comprehensive_predict(self, last_number: int = None, 
                            recent_data: pd.DataFrame = None) -> Dict:
        """
        综合预测方法
        
        Args:
            last_number: 上一期开奖号码
            recent_data: 最近的数据
            
        Returns:
            综合预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        results = {}
        
        # 1. 基于历史频率
        results['frequency_predictions'] = self.predict_by_frequency(5)
        
        # 2. 基于各位数字频率
        results['position_predictions'] = self.predict_by_position()
        
        # 3. 基于和值跨度
        results['sum_span_predictions'] = self.predict_by_sum_span()
        
        # 4. 基于形态
        results['pattern_predictions'] = self.predict_by_pattern()
        
        # 5. 基于转移概率
        if last_number is not None:
            results['transition_predictions'] = self.predict_by_transition(last_number, 5)
        
        # 6. 热号冷号分析
        results['hot_cold_analysis'] = self.get_hot_cold_numbers()
        
        return results
    
    def save_model(self, model_path: str = 'models/frequency_model.pkl'):
        """保存模型"""
        if self.is_trained:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            model_data = {
                'number_freq': self.number_freq,
                'position_freq': self.position_freq,
                'sum_freq': self.sum_freq,
                'span_freq': self.span_freq,
                'pattern_freq': self.pattern_freq,
                'transition_freq': dict(self.transition_freq),
                'recent_weight': self.recent_weight,
                'is_trained': self.is_trained
            }
            joblib.dump(model_data, model_path)
            print(f"频率模型已保存到: {model_path}")
    
    def load_model(self, model_path: str = 'models/frequency_model.pkl'):
        """加载模型"""
        try:
            model_data = joblib.load(model_path)
            self.number_freq = model_data['number_freq']
            self.position_freq = model_data['position_freq']
            self.sum_freq = model_data['sum_freq']
            self.span_freq = model_data['span_freq']
            self.pattern_freq = model_data['pattern_freq']
            self.transition_freq = defaultdict(lambda: defaultdict(int), model_data['transition_freq'])
            self.recent_weight = model_data['recent_weight']
            self.is_trained = model_data['is_trained']
            print("频率模型加载成功")
        except Exception as e:
            print(f"频率模型加载失败: {e}")


if __name__ == "__main__":
    # 测试频率模型
    from ..data_processor import LotteryDataProcessor
    
    # 加载数据
    processor = LotteryDataProcessor()
    data = processor.clean_data()
    
    print(f"数据大小: {len(data)}")
    
    # 创建和训练模型
    freq_predictor = FrequencyLotteryPredictor()
    
    print("开始训练频率模型...")
    train_stats = freq_predictor.train(data)
    print(f"训练统计: {train_stats}")
    
    # 综合预测
    last_number = data.iloc[-1]['开奖号码']
    predictions = freq_predictor.comprehensive_predict(last_number)
    
    print(f"\n基于频率的预测结果:")
    print(f"历史频率前5: {predictions['frequency_predictions']}")
    print(f"转移概率前5: {predictions['transition_predictions']}")
    print(f"热号: {predictions['hot_cold_analysis']['hot_numbers'][:5]}")
    
    # 保存模型
    freq_predictor.save_model()
