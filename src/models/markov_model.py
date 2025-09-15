"""
马尔可夫链模型
基于状态转移概率预测彩票号码
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import List, Tuple, Dict, Optional
import joblib
import os


class MarkovLotteryPredictor:
    """基于马尔可夫链的彩票预测器"""
    
    def __init__(self, order: int = 1, smoothing: float = 0.01):
        """
        初始化马尔可夫预测器
        
        Args:
            order: 马尔可夫链的阶数（考虑前几期的影响）
            smoothing: 平滑参数，避免零概率
        """
        self.order = order
        self.smoothing = smoothing
        self.transition_matrix = {}
        self.state_counts = defaultdict(int)
        self.transition_counts = defaultdict(lambda: defaultdict(int))
        self.is_trained = False
        
    def _create_states(self, numbers: np.ndarray) -> List[Tuple]:
        """
        创建状态序列
        
        Args:
            numbers: 开奖号码序列
            
        Returns:
            状态序列
        """
        states = []
        for i in range(len(numbers) - self.order):
            if self.order == 1:
                state = numbers[i]
            else:
                state = tuple(numbers[i:i + self.order])
            states.append(state)
        return states
    
    def _create_transitions(self, numbers: np.ndarray) -> List[Tuple]:
        """
        创建状态转移序列
        
        Args:
            numbers: 开奖号码序列
            
        Returns:
            (当前状态, 下一状态) 的转移序列
        """
        transitions = []
        for i in range(len(numbers) - self.order):
            if self.order == 1:
                current_state = numbers[i]
            else:
                current_state = tuple(numbers[i:i + self.order])
            
            next_state = numbers[i + self.order]
            transitions.append((current_state, next_state))
        
        return transitions
    
    def train(self, numbers: np.ndarray) -> Dict:
        """
        训练马尔可夫链模型
        
        Args:
            numbers: 历史开奖号码数组
            
        Returns:
            训练统计信息
        """
        print(f"开始训练{self.order}阶马尔可夫链模型...")
        
        # 创建状态和转移
        states = self._create_states(numbers)
        transitions = self._create_transitions(numbers)
        
        # 统计状态出现次数
        for state in states:
            self.state_counts[state] += 1
        
        # 统计状态转移次数
        for current_state, next_state in transitions:
            self.transition_counts[current_state][next_state] += 1
        
        # 构建转移概率矩阵
        self._build_transition_matrix()
        
        self.is_trained = True
        
        # 返回统计信息
        stats = {
            'order': self.order,
            'total_states': len(self.state_counts),
            'total_transitions': len(transitions),
            'unique_numbers': len(set(numbers)),
            'smoothing': self.smoothing
        }
        
        print("马尔可夫链模型训练完成")
        return stats
    
    def _build_transition_matrix(self):
        """构建转移概率矩阵"""
        self.transition_matrix = {}
        
        for current_state in self.transition_counts:
            self.transition_matrix[current_state] = {}
            total_transitions = sum(self.transition_counts[current_state].values())
            
            # 获取所有可能的下一状态
            all_next_states = set()
            for next_states in self.transition_counts.values():
                all_next_states.update(next_states.keys())
            
            # 计算转移概率（加入平滑）
            for next_state in all_next_states:
                count = self.transition_counts[current_state].get(next_state, 0)
                # 拉普拉斯平滑
                probability = (count + self.smoothing) / (total_transitions + self.smoothing * len(all_next_states))
                self.transition_matrix[current_state][next_state] = probability
    
    def predict_next_number(self, recent_numbers: np.ndarray, 
                          method: str = 'max_prob') -> int:
        """
        预测下一个号码
        
        Args:
            recent_numbers: 最近的开奖号码
            method: 预测方法 ('max_prob', 'sampling')
            
        Returns:
            预测的号码
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if len(recent_numbers) < self.order:
            raise ValueError(f"需要至少{self.order}个历史数据点")
        
        # 构建当前状态
        if self.order == 1:
            current_state = recent_numbers[-1]
        else:
            current_state = tuple(recent_numbers[-self.order:])
        
        # 如果当前状态不在转移矩阵中，返回随机预测
        if current_state not in self.transition_matrix:
            return np.random.randint(0, 1000)
        
        transitions = self.transition_matrix[current_state]
        
        if method == 'max_prob':
            # 返回概率最大的下一状态
            return max(transitions, key=transitions.get)
        elif method == 'sampling':
            # 按概率采样
            next_states = list(transitions.keys())
            probabilities = list(transitions.values())
            return np.random.choice(next_states, p=probabilities)
        else:
            raise ValueError("未知的预测方法")
    
    def predict_next_numbers(self, recent_numbers: np.ndarray, 
                           steps: int = 5, method: str = 'max_prob') -> List[int]:
        """
        预测接下来几期的号码
        
        Args:
            recent_numbers: 最近的开奖号码
            steps: 预测步数
            method: 预测方法
            
        Returns:
            预测的号码列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = []
        current_sequence = recent_numbers.copy()
        
        for _ in range(steps):
            next_number = self.predict_next_number(current_sequence, method)
            predictions.append(next_number)
            
            # 更新序列
            current_sequence = np.append(current_sequence, next_number)
            if len(current_sequence) > 50:  # 保持序列长度合理
                current_sequence = current_sequence[-50:]
        
        return predictions
    
    def get_transition_probabilities(self, recent_numbers: np.ndarray, 
                                   top_k: int = 10) -> List[Tuple[int, float]]:
        """
        获取状态转移概率
        
        Args:
            recent_numbers: 最近的开奖号码
            top_k: 返回前k个最可能的号码
            
        Returns:
            (号码, 概率) 的列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if len(recent_numbers) < self.order:
            raise ValueError(f"需要至少{self.order}个历史数据点")
        
        # 构建当前状态
        if self.order == 1:
            current_state = recent_numbers[-1]
        else:
            current_state = tuple(recent_numbers[-self.order:])
        
        if current_state not in self.transition_matrix:
            return []
        
        transitions = self.transition_matrix[current_state]
        
        # 按概率排序
        sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_transitions[:top_k]
    
    def predict_with_confidence(self, recent_numbers: np.ndarray,
                              num_simulations: int = 1000,
                              deterministic: bool = True) -> Dict:
        """
        预测并计算置信度

        Args:
            recent_numbers: 最近的开奖号码
            num_simulations: 模拟次数（仅在非确定性模式下使用）
            deterministic: 是否使用确定性预测（推荐True）

        Returns:
            预测结果和置信度
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")

        if deterministic:
            # 确定性预测：直接基于转移概率
            return self._deterministic_predict(recent_numbers)
        else:
            # 随机性预测：蒙特卡洛模拟（固定随机种子保证可重复性）
            return self._stochastic_predict(recent_numbers, num_simulations)

    def _deterministic_predict(self, recent_numbers: np.ndarray) -> Dict:
        """确定性预测方法"""
        if len(recent_numbers) < self.order:
            raise ValueError(f"需要至少{self.order}个历史数据点")

        # 构建当前状态
        if self.order == 1:
            current_state = recent_numbers[-1]
        else:
            current_state = tuple(recent_numbers[-self.order:])

        # 如果当前状态不在转移矩阵中，尝试智能fallback
        if current_state not in self.transition_matrix:
            return self._smart_fallback_prediction(current_state, recent_numbers)

        # 获取转移概率
        transitions = self.transition_matrix[current_state]

        # 按概率排序
        sorted_transitions = sorted(transitions.items(), key=lambda x: x[1], reverse=True)

        # 返回前5个最可能的结果
        top_predictions = sorted_transitions[:5]

        # 计算熵（不确定性度量）
        probs = np.array([prob for _, prob in sorted_transitions])
        entropy = -np.sum(probs * np.log2(probs + 1e-10))

        return {
            'predictions': top_predictions,
            'simulation_count': 0,  # 确定性预测不需要模拟
            'entropy': entropy,
            'current_state': current_state,
            'method': 'deterministic'
        }

    def _stochastic_predict(self, recent_numbers: np.ndarray, num_simulations: int) -> Dict:
        """随机性预测方法（固定种子保证可重复性）"""
        # 固定随机种子，确保相同输入产生相同结果
        seed = hash(tuple(recent_numbers[-self.order:])) % (2**32)
        np.random.seed(seed)

        # 进行多次模拟
        simulation_results = []
        for _ in range(num_simulations):
            pred = self.predict_next_number(recent_numbers, method='sampling')
            simulation_results.append(pred)

        # 统计结果
        unique, counts = np.unique(simulation_results, return_counts=True)
        probabilities = counts / num_simulations

        # 排序并返回前5个
        prob_pairs = list(zip(unique, probabilities))
        prob_pairs.sort(key=lambda x: x[1], reverse=True)

        return {
            'predictions': prob_pairs[:5],
            'simulation_count': num_simulations,
            'entropy': -np.sum(probabilities * np.log2(probabilities + 1e-10)),
            'method': 'stochastic',
            'seed': seed
        }

    def _smart_fallback_prediction(self, current_state, recent_numbers: np.ndarray) -> Dict:
        """智能fallback预测：尝试多种策略"""

        # 策略1：降阶预测（2阶->1阶）
        if self.order > 1:
            # 尝试使用最后一个数字作为1阶状态
            last_number = recent_numbers[-1]
            one_order_matches = []

            for state, transitions in self.transition_matrix.items():
                if isinstance(state, tuple) and state[-1] == last_number:
                    # 找到以当前数字结尾的状态
                    for next_num, prob in transitions.items():
                        one_order_matches.append((next_num, prob))

            if one_order_matches:
                # 合并相同数字的概率
                combined_probs = {}
                for num, prob in one_order_matches:
                    combined_probs[num] = combined_probs.get(num, 0) + prob

                # 归一化概率
                total_prob = sum(combined_probs.values())
                if total_prob > 0:
                    normalized_probs = [(num, prob/total_prob) for num, prob in combined_probs.items()]
                    normalized_probs.sort(key=lambda x: x[1], reverse=True)

                    return {
                        'predictions': normalized_probs[:5],
                        'simulation_count': 0,
                        'entropy': -sum(p * np.log2(p + 1e-10) for _, p in normalized_probs),
                        'current_state': current_state,
                        'method': 'fallback_reduced_order'
                    }

        # 策略2：相似状态预测
        similar_predictions = self._find_similar_state_predictions(current_state)
        if similar_predictions:
            return similar_predictions

        # 策略3：使用全局频率分布（最后的备选）
        return self._fallback_prediction()

    def _find_similar_state_predictions(self, target_state) -> Dict:
        """寻找相似状态进行预测"""
        if self.order == 1:
            return None

        # 对于2阶马尔可夫链，寻找包含目标状态中任一数字的状态
        target_numbers = target_state if isinstance(target_state, tuple) else (target_state,)
        similar_states = []

        for state, transitions in self.transition_matrix.items():
            if isinstance(state, tuple):
                # 计算状态相似度（共同数字个数）
                common_count = len(set(target_numbers) & set(state))
                if common_count > 0:
                    # 加权：相似度越高权重越大
                    weight = common_count / len(target_numbers)
                    for next_num, prob in transitions.items():
                        similar_states.append((next_num, prob * weight))

        if similar_states:
            # 合并相同数字的概率
            combined_probs = {}
            for num, prob in similar_states:
                combined_probs[num] = combined_probs.get(num, 0) + prob

            # 归一化并排序
            total_prob = sum(combined_probs.values())
            if total_prob > 0:
                normalized_probs = [(num, prob/total_prob) for num, prob in combined_probs.items()]
                normalized_probs.sort(key=lambda x: x[1], reverse=True)

                return {
                    'predictions': normalized_probs[:5],
                    'simulation_count': 0,
                    'entropy': -sum(p * np.log2(p + 1e-10) for _, p in normalized_probs),
                    'current_state': target_state,
                    'method': 'fallback_similar_states'
                }

        return None

    def _fallback_prediction(self) -> Dict:
        """当前状态不在转移矩阵中时的备用预测"""
        # 使用全局频率分布
        all_numbers = []
        for state_transitions in self.transition_matrix.values():
            for number, prob in state_transitions.items():
                all_numbers.extend([number] * int(prob * 1000))

        if not all_numbers:
            # 如果没有数据，返回随机预测
            random_predictions = [(i, 0.001) for i in range(5)]
            return {
                'predictions': random_predictions,
                'simulation_count': 0,
                'entropy': 0,
                'method': 'fallback_random'
            }

        # 统计全局频率
        unique, counts = np.unique(all_numbers, return_counts=True)
        probabilities = counts / len(all_numbers)

        # 排序并返回前5个
        prob_pairs = list(zip(unique, probabilities))
        prob_pairs.sort(key=lambda x: x[1], reverse=True)

        return {
            'predictions': prob_pairs[:5],
            'simulation_count': 0,
            'entropy': -np.sum(probabilities * np.log2(probabilities + 1e-10)),
            'method': 'fallback_global'
        }
    
    def analyze_state_stability(self) -> Dict:
        """分析状态稳定性"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        stability_scores = {}
        
        for state in self.transition_matrix:
            transitions = self.transition_matrix[state]
            
            # 计算熵（不确定性）
            probs = np.array(list(transitions.values()))
            entropy = -np.sum(probs * np.log2(probs + 1e-10))
            
            # 计算最大概率
            max_prob = max(probs)
            
            # 稳定性分数（最大概率高且熵低表示稳定）
            stability = max_prob / (entropy + 1)
            
            stability_scores[state] = {
                'entropy': entropy,
                'max_probability': max_prob,
                'stability_score': stability,
                'transition_count': len(transitions)
            }
        
        return stability_scores
    
    def evaluate_model(self, test_numbers: np.ndarray) -> Dict:
        """
        评估模型性能
        
        Args:
            test_numbers: 测试数据
            
        Returns:
            评估指标
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        correct_predictions = 0
        total_predictions = 0
        prediction_errors = []
        
        for i in range(self.order, len(test_numbers)):
            # 使用前面的数据预测当前数据
            recent = test_numbers[:i]
            if len(recent) >= self.order:
                predicted = self.predict_next_number(recent[-self.order:])
                actual = test_numbers[i]
                
                if predicted == actual:
                    correct_predictions += 1
                
                error = abs(predicted - actual)
                prediction_errors.append(error)
                total_predictions += 1
        
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        mae = np.mean(prediction_errors) if prediction_errors else 0
        
        return {
            'accuracy': accuracy,
            'mae': mae,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions
        }
    
    def save_model(self, model_path: str = 'models/markov_model.pkl'):
        """保存模型"""
        if self.is_trained:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            model_data = {
                'order': self.order,
                'smoothing': self.smoothing,
                'transition_matrix': dict(self.transition_matrix),
                'state_counts': dict(self.state_counts),
                'transition_counts': {k: dict(v) for k, v in self.transition_counts.items()},
                'is_trained': self.is_trained
            }
            joblib.dump(model_data, model_path)
            print(f"马尔可夫模型已保存到: {model_path}")
    
    def load_model(self, model_path: str = 'models/markov_model.pkl'):
        """加载模型"""
        try:
            model_data = joblib.load(model_path)
            self.order = model_data['order']
            self.smoothing = model_data['smoothing']
            self.transition_matrix = model_data['transition_matrix']
            self.state_counts = defaultdict(int, model_data['state_counts'])
            self.transition_counts = defaultdict(
                lambda: defaultdict(int),
                {k: defaultdict(int, v) for k, v in model_data['transition_counts'].items()}
            )
            self.is_trained = model_data['is_trained']
            print("马尔可夫模型加载成功")
        except Exception as e:
            print(f"马尔可夫模型加载失败: {e}")


if __name__ == "__main__":
    # 测试马尔可夫模型
    from ..data_processor import LotteryDataProcessor
    
    # 加载数据
    processor = LotteryDataProcessor()
    data = processor.clean_data()
    numbers = data['开奖号码'].values
    
    print(f"数据大小: {len(numbers)}")
    
    # 创建和训练模型
    markov_predictor = MarkovLotteryPredictor(order=2)  # 使用2阶马尔可夫链
    
    # 使用前80%的数据训练
    train_size = int(len(numbers) * 0.8)
    train_numbers = numbers[:train_size]
    test_numbers = numbers[train_size:]
    
    print("开始训练马尔可夫模型...")
    train_stats = markov_predictor.train(train_numbers)
    print(f"训练统计: {train_stats}")
    
    # 预测
    recent_numbers = numbers[-10:]
    predictions = markov_predictor.predict_next_numbers(recent_numbers, 5)
    print(f"预测的下5期号码: {predictions}")
    
    # 获取转移概率
    transition_probs = markov_predictor.get_transition_probabilities(recent_numbers, 5)
    print("转移概率:")
    for num, prob in transition_probs:
        print(f"号码 {num:03d}: {prob:.4f}")
    
    # 置信度预测
    confidence_pred = markov_predictor.predict_with_confidence(recent_numbers)
    print("置信度预测:")
    for num, prob in confidence_pred['predictions']:
        print(f"号码 {num:03d}: {prob:.3f}")
    
    # 评估模型
    evaluation = markov_predictor.evaluate_model(test_numbers)
    print(f"模型评估: {evaluation}")
    
    # 保存模型
    markov_predictor.save_model()
