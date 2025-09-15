"""
集成模型
结合多种算法的预测结果，提供更准确的预测
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import joblib
import os
from .lstm_model import LSTMLotteryPredictor
from .arima_model import ARIMALotteryPredictor
from .frequency_model import FrequencyLotteryPredictor
from .markov_model import MarkovLotteryPredictor


class EnsembleLotteryPredictor:
    """集成彩票预测器"""
    
    def __init__(self, weights: Dict[str, float] = None):
        """
        初始化集成预测器
        
        Args:
            weights: 各模型的权重
        """
        self.weights = weights or {
            'lstm': 0.3,
            'arima': 0.2,
            'frequency': 0.3,
            'markov': 0.2
        }
        
        # 初始化各个模型
        self.lstm_model = LSTMLotteryPredictor()
        self.arima_model = ARIMALotteryPredictor()
        self.frequency_model = FrequencyLotteryPredictor()
        self.markov_model = MarkovLotteryPredictor(order=2)
        
        self.is_trained = False
        self.model_performances = {}
        
    def train_all_models(self, data: pd.DataFrame, 
                        train_lstm: bool = True,
                        train_arima: bool = True,
                        train_frequency: bool = True,
                        train_markov: bool = True) -> Dict:
        """
        训练所有模型
        
        Args:
            data: 训练数据
            train_lstm: 是否训练LSTM
            train_arima: 是否训练ARIMA
            train_frequency: 是否训练频率模型
            train_markov: 是否训练马尔可夫模型
            
        Returns:
            训练结果
        """
        print("开始训练集成模型...")
        
        numbers = data['开奖号码'].values
        train_results = {}
        
        # 训练LSTM模型
        if train_lstm:
            try:
                print("训练LSTM模型...")
                lstm_history = self.lstm_model.train(numbers, epochs=50)
                train_results['lstm'] = {'status': 'success', 'history': lstm_history}
                print("LSTM模型训练完成")
            except Exception as e:
                print(f"LSTM模型训练失败: {e}")
                train_results['lstm'] = {'status': 'failed', 'error': str(e)}
        
        # 训练ARIMA模型
        if train_arima:
            try:
                print("训练ARIMA模型...")
                arima_info = self.arima_model.train(numbers)
                train_results['arima'] = {'status': 'success', 'info': arima_info}
                print("ARIMA模型训练完成")
            except Exception as e:
                print(f"ARIMA模型训练失败: {e}")
                train_results['arima'] = {'status': 'failed', 'error': str(e)}
        
        # 训练频率模型
        if train_frequency:
            try:
                print("训练频率模型...")
                freq_stats = self.frequency_model.train(data)
                train_results['frequency'] = {'status': 'success', 'stats': freq_stats}
                print("频率模型训练完成")
            except Exception as e:
                print(f"频率模型训练失败: {e}")
                train_results['frequency'] = {'status': 'failed', 'error': str(e)}
        
        # 训练马尔可夫模型
        if train_markov:
            try:
                print("训练马尔可夫模型...")
                markov_stats = self.markov_model.train(numbers)
                train_results['markov'] = {'status': 'success', 'stats': markov_stats}
                print("马尔可夫模型训练完成")
            except Exception as e:
                print(f"马尔可夫模型训练失败: {e}")
                train_results['markov'] = {'status': 'failed', 'error': str(e)}
        
        self.is_trained = True
        print("集成模型训练完成")
        
        return train_results
    
    def predict_ensemble(self, recent_numbers: np.ndarray, 
                        recent_data: pd.DataFrame = None,
                        num_predictions: int = 5) -> Dict:
        """
        集成预测
        
        Args:
            recent_numbers: 最近的开奖号码
            recent_data: 最近的数据DataFrame
            num_predictions: 预测数量
            
        Returns:
            集成预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = {}
        
        # LSTM预测
        try:
            if self.lstm_model.is_trained:
                lstm_preds = self.lstm_model.predict_next_numbers(recent_numbers, num_predictions)
                predictions['lstm'] = lstm_preds
        except Exception as e:
            print(f"LSTM预测失败: {e}")
            predictions['lstm'] = []
        
        # ARIMA预测
        try:
            if self.arima_model.is_trained:
                arima_preds = self.arima_model.predict_next_numbers(num_predictions)
                predictions['arima'] = arima_preds
        except Exception as e:
            print(f"ARIMA预测失败: {e}")
            predictions['arima'] = []
        
        # 频率预测
        try:
            if self.frequency_model.is_trained:
                freq_preds = self.frequency_model.predict_by_frequency(num_predictions)
                predictions['frequency'] = [pred[0] for pred in freq_preds]
        except Exception as e:
            print(f"频率预测失败: {e}")
            predictions['frequency'] = []
        
        # 马尔可夫预测
        try:
            if self.markov_model.is_trained:
                markov_preds = self.markov_model.predict_next_numbers(recent_numbers, num_predictions)
                predictions['markov'] = markov_preds
        except Exception as e:
            print(f"马尔可夫预测失败: {e}")
            predictions['markov'] = []
        
        return predictions
    
    def weighted_ensemble_prediction(self, recent_numbers: np.ndarray,
                                   recent_data: pd.DataFrame = None,
                                   num_predictions: int = 5) -> List[Tuple[int, float]]:
        """
        加权集成预测
        
        Args:
            recent_numbers: 最近的开奖号码
            recent_data: 最近的数据
            num_predictions: 预测数量
            
        Returns:
            (号码, 综合概率) 的列表
        """
        # 获取各模型预测
        predictions = self.predict_ensemble(recent_numbers, recent_data, num_predictions * 2)
        
        # 统计各号码的加权得分
        number_scores = {}
        
        for model_name, model_preds in predictions.items():
            if not model_preds:
                continue
                
            weight = self.weights.get(model_name, 0)
            
            # 为每个预测号码分配得分（排名越前得分越高）
            for i, number in enumerate(model_preds[:num_predictions]):
                score = weight * (num_predictions - i) / num_predictions
                number_scores[number] = number_scores.get(number, 0) + score
        
        # 按得分排序
        sorted_predictions = sorted(number_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 归一化概率
        total_score = sum(score for _, score in sorted_predictions)
        if total_score > 0:
            normalized_predictions = [(num, score/total_score) for num, score in sorted_predictions]
        else:
            normalized_predictions = [(num, 1.0/len(sorted_predictions)) for num, _ in sorted_predictions]
        
        return normalized_predictions[:num_predictions]
    
    def voting_ensemble_prediction(self, recent_numbers: np.ndarray,
                                 recent_data: pd.DataFrame = None,
                                 num_predictions: int = 5) -> List[Tuple[int, int]]:
        """
        投票集成预测
        
        Args:
            recent_numbers: 最近的开奖号码
            recent_data: 最近的数据
            num_predictions: 预测数量
            
        Returns:
            (号码, 投票数) 的列表
        """
        # 获取各模型预测
        predictions = self.predict_ensemble(recent_numbers, recent_data, num_predictions)
        
        # 统计投票
        vote_counts = {}
        
        for model_name, model_preds in predictions.items():
            if not model_preds:
                continue
                
            for number in model_preds[:num_predictions]:
                vote_counts[number] = vote_counts.get(number, 0) + 1
        
        # 按投票数排序
        sorted_votes = sorted(vote_counts.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_votes[:num_predictions]
    
    def comprehensive_analysis(self, recent_numbers: np.ndarray,
                             recent_data: pd.DataFrame = None) -> Dict:
        """
        综合分析
        
        Args:
            recent_numbers: 最近的开奖号码
            recent_data: 最近的数据
            
        Returns:
            综合分析结果
        """
        analysis = {}
        
        # 各模型单独预测
        individual_predictions = self.predict_ensemble(recent_numbers, recent_data, 5)
        analysis['individual_predictions'] = individual_predictions
        
        # 加权集成预测
        weighted_pred = self.weighted_ensemble_prediction(recent_numbers, recent_data, 5)
        analysis['weighted_ensemble'] = weighted_pred
        
        # 投票集成预测
        voting_pred = self.voting_ensemble_prediction(recent_numbers, recent_data, 5)
        analysis['voting_ensemble'] = voting_pred
        
        # 频率分析详情
        if self.frequency_model.is_trained:
            try:
                last_number = recent_numbers[-1] if len(recent_numbers) > 0 else None
                freq_analysis = self.frequency_model.comprehensive_predict(last_number, recent_data)
                analysis['frequency_analysis'] = freq_analysis
            except Exception as e:
                print(f"频率分析失败: {e}")
        
        # 马尔可夫转移概率
        if self.markov_model.is_trained:
            try:
                transition_probs = self.markov_model.get_transition_probabilities(recent_numbers, 10)
                analysis['markov_transitions'] = transition_probs
            except Exception as e:
                print(f"马尔可夫分析失败: {e}")
        
        return analysis
    
    def evaluate_ensemble(self, test_data: pd.DataFrame) -> Dict:
        """
        评估集成模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        test_numbers = test_data['开奖号码'].values
        evaluation_results = {}
        
        # 评估各个模型
        for model_name, model in [
            ('lstm', self.lstm_model),
            ('arima', self.arima_model),
            ('frequency', self.frequency_model),
            ('markov', self.markov_model)
        ]:
            try:
                if hasattr(model, 'evaluate_model') and model.is_trained:
                    eval_result = model.evaluate_model(test_numbers)
                    evaluation_results[model_name] = eval_result
            except Exception as e:
                print(f"{model_name}模型评估失败: {e}")
                evaluation_results[model_name] = {'error': str(e)}
        
        return evaluation_results
    
    def save_ensemble(self, base_path: str = 'models/'):
        """保存所有模型"""
        os.makedirs(base_path, exist_ok=True)
        
        # 保存各个模型
        if self.lstm_model.is_trained:
            self.lstm_model.save_model(f'{base_path}lstm_model.h5', f'{base_path}lstm_scaler.pkl')
        
        if self.arima_model.is_trained:
            self.arima_model.save_model(f'{base_path}arima_model.pkl')
        
        if self.frequency_model.is_trained:
            self.frequency_model.save_model(f'{base_path}frequency_model.pkl')
        
        if self.markov_model.is_trained:
            self.markov_model.save_model(f'{base_path}markov_model.pkl')
        
        # 保存集成模型配置
        ensemble_config = {
            'weights': self.weights,
            'is_trained': self.is_trained,
            'model_performances': self.model_performances
        }
        joblib.dump(ensemble_config, f'{base_path}ensemble_config.pkl')
        
        print(f"集成模型已保存到: {base_path}")
    
    def load_ensemble(self, base_path: str = 'models/'):
        """加载所有模型"""
        try:
            # 加载各个模型
            self.lstm_model.load_model(f'{base_path}lstm_model.h5', f'{base_path}lstm_scaler.pkl')
            self.arima_model.load_model(f'{base_path}arima_model.pkl')
            self.frequency_model.load_model(f'{base_path}frequency_model.pkl')
            self.markov_model.load_model(f'{base_path}markov_model.pkl')
            
            # 加载集成配置
            ensemble_config = joblib.load(f'{base_path}ensemble_config.pkl')
            self.weights = ensemble_config['weights']
            self.is_trained = ensemble_config['is_trained']
            self.model_performances = ensemble_config['model_performances']
            
            print("集成模型加载成功")
        except Exception as e:
            print(f"集成模型加载失败: {e}")


if __name__ == "__main__":
    # 测试集成模型
    from ..data_processor import LotteryDataProcessor
    
    # 加载数据
    processor = LotteryDataProcessor()
    data = processor.clean_data()
    
    print(f"数据大小: {len(data)}")
    
    # 创建集成模型
    ensemble = EnsembleLotteryPredictor()
    
    # 使用前80%的数据训练
    train_size = int(len(data) * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    print("开始训练集成模型...")
    train_results = ensemble.train_all_models(train_data)
    
    # 预测
    recent_numbers = data['开奖号码'].values[-10:]
    recent_data = data.tail(30)
    
    print("进行综合分析...")
    analysis = ensemble.comprehensive_analysis(recent_numbers, recent_data)
    
    print("加权集成预测:")
    for num, prob in analysis['weighted_ensemble']:
        print(f"号码 {num:03d}: {prob:.3f}")
    
    print("投票集成预测:")
    for num, votes in analysis['voting_ensemble']:
        print(f"号码 {num:03d}: {votes}票")
    
    # 保存模型
    ensemble.save_ensemble()
