"""
LSTM神经网络模型
用于彩票号码的时间序列预测
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


class LSTMLotteryPredictor:
    """LSTM彩票预测器"""
    
    def __init__(self, sequence_length: int = 20, embedding_dim: int = 50):
        """
        初始化LSTM预测器
        
        Args:
            sequence_length: 输入序列长度
            embedding_dim: 嵌入维度
        """
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_trained = False
        
    def _prepare_data(self, numbers: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """准备训练数据"""
        # 归一化数据
        numbers_scaled = self.scaler.fit_transform(numbers.reshape(-1, 1)).flatten()
        
        X, y = [], []
        for i in range(self.sequence_length, len(numbers_scaled)):
            X.append(numbers_scaled[i-self.sequence_length:i])
            y.append(numbers_scaled[i])
        
        return np.array(X), np.array(y)
    
    def _build_model(self) -> Sequential:
        """构建LSTM模型"""
        model = Sequential([
            # 第一层LSTM
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, 1)),
            Dropout(0.2),
            
            # 第二层LSTM
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            
            # 第三层LSTM
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            # 全连接层
            Dense(25),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, numbers: np.ndarray, epochs: int = 100, batch_size: int = 32, 
              validation_split: float = 0.2) -> dict:
        """
        训练LSTM模型
        
        Args:
            numbers: 历史开奖号码数组
            epochs: 训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
            
        Returns:
            训练历史
        """
        print("准备训练数据...")
        X, y = self._prepare_data(numbers)
        
        # 重塑数据为LSTM输入格式
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # 分割训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        print(f"训练集大小: {X_train.shape}")
        print(f"测试集大小: {X_test.shape}")
        
        # 构建模型
        self.model = self._build_model()
        print("模型结构:")
        self.model.summary()
        
        # 设置回调函数
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            ModelCheckpoint(
                'models/lstm_best_model.h5',
                monitor='val_loss',
                save_best_only=True
            )
        ]
        
        # 训练模型
        print("开始训练...")
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        self.is_trained = True
        
        # 评估模型
        train_loss = self.model.evaluate(X_train, y_train, verbose=0)
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"训练集损失: {train_loss}")
        print(f"测试集损失: {test_loss}")
        
        return history.history
    
    def predict_next_numbers(self, recent_numbers: np.ndarray, 
                           num_predictions: int = 5) -> List[int]:
        """
        预测下一期可能的号码
        
        Args:
            recent_numbers: 最近的开奖号码
            num_predictions: 预测数量
            
        Returns:
            预测的号码列表
        """
        if not self.is_trained or self.model is None:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        # 使用最近的序列进行预测
        if len(recent_numbers) < self.sequence_length:
            raise ValueError(f"需要至少{self.sequence_length}个历史数据点")
        
        # 取最近的序列
        sequence = recent_numbers[-self.sequence_length:]
        
        # 归一化
        sequence_scaled = self.scaler.transform(sequence.reshape(-1, 1)).flatten()
        
        predictions = []
        current_sequence = sequence_scaled.copy()
        
        for _ in range(num_predictions):
            # 准备输入
            X_pred = current_sequence[-self.sequence_length:].reshape(1, self.sequence_length, 1)
            
            # 预测
            pred_scaled = self.model.predict(X_pred, verbose=0)[0][0]
            
            # 反归一化
            pred = self.scaler.inverse_transform([[pred_scaled]])[0][0]
            
            # 确保预测值在有效范围内
            pred = max(0, min(999, round(pred)))
            predictions.append(pred)
            
            # 更新序列
            current_sequence = np.append(current_sequence[1:], pred_scaled)
        
        return predictions
    
    def predict_with_probability(self, recent_numbers: np.ndarray, 
                               num_samples: int = 100) -> List[Tuple[int, float]]:
        """
        预测号码及其概率
        
        Args:
            recent_numbers: 最近的开奖号码
            num_samples: 采样次数
            
        Returns:
            (号码, 概率) 的列表
        """
        if not self.is_trained or self.model is None:
            raise ValueError("模型尚未训练")
        
        # 多次预测获取概率分布
        all_predictions = []
        for _ in range(num_samples):
            preds = self.predict_next_numbers(recent_numbers, 1)
            all_predictions.extend(preds)
        
        # 计算概率
        unique, counts = np.unique(all_predictions, return_counts=True)
        probabilities = counts / len(all_predictions)
        
        # 排序并返回前5个
        prob_pairs = list(zip(unique, probabilities))
        prob_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return prob_pairs[:5]
    
    def save_model(self, model_path: str = 'models/lstm_model.h5', 
                   scaler_path: str = 'models/lstm_scaler.pkl'):
        """保存模型和缩放器"""
        if self.model is not None:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.model.save(model_path)
            joblib.dump(self.scaler, scaler_path)
            print(f"模型已保存到: {model_path}")
            print(f"缩放器已保存到: {scaler_path}")
    
    def load_model(self, model_path: str = 'models/lstm_model.h5',
                   scaler_path: str = 'models/lstm_scaler.pkl'):
        """加载模型和缩放器"""
        try:
            self.model = load_model(model_path)
            self.scaler = joblib.load(scaler_path)
            self.is_trained = True
            print("模型加载成功")
        except Exception as e:
            print(f"模型加载失败: {e}")
    
    def evaluate_model(self, test_numbers: np.ndarray) -> dict:
        """评估模型性能"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        X_test, y_test = self._prepare_data(test_numbers)
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
        
        # 预测
        y_pred = self.model.predict(X_test)
        
        # 反归一化
        y_test_orig = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_orig = self.scaler.inverse_transform(y_pred).flatten()
        
        # 计算指标
        mae = np.mean(np.abs(y_test_orig - y_pred_orig))
        mse = np.mean((y_test_orig - y_pred_orig) ** 2)
        rmse = np.sqrt(mse)
        
        # 计算准确率（允许一定误差范围）
        accuracy_10 = np.mean(np.abs(y_test_orig - y_pred_orig) <= 10)
        accuracy_50 = np.mean(np.abs(y_test_orig - y_pred_orig) <= 50)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'accuracy_within_10': accuracy_10,
            'accuracy_within_50': accuracy_50
        }


if __name__ == "__main__":
    # 测试LSTM模型
    from ..data_processor import LotteryDataProcessor
    
    # 加载数据
    processor = LotteryDataProcessor()
    data = processor.clean_data()
    numbers = data['开奖号码'].values
    
    print(f"数据大小: {len(numbers)}")
    
    # 创建和训练模型
    lstm_predictor = LSTMLotteryPredictor(sequence_length=20)
    
    # 使用前80%的数据训练
    train_size = int(len(numbers) * 0.8)
    train_numbers = numbers[:train_size]
    test_numbers = numbers[train_size:]
    
    print("开始训练LSTM模型...")
    history = lstm_predictor.train(train_numbers, epochs=50)
    
    # 预测
    recent_numbers = numbers[-20:]
    predictions = lstm_predictor.predict_next_numbers(recent_numbers, 5)
    print(f"预测的下5期号码: {predictions}")
    
    # 预测概率
    prob_predictions = lstm_predictor.predict_with_probability(recent_numbers)
    print("预测概率:")
    for num, prob in prob_predictions:
        print(f"号码 {num:03d}: {prob:.3f}")
    
    # 保存模型
    lstm_predictor.save_model()
