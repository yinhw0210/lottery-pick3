"""
ARIMA时间序列模型
用于彩票号码的时间序列预测
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
import warnings
from typing import List, Tuple, Dict
import joblib
import os

warnings.filterwarnings('ignore')


class ARIMALotteryPredictor:
    """ARIMA彩票预测器"""
    
    def __init__(self, order: Tuple[int, int, int] = None):
        """
        初始化ARIMA预测器
        
        Args:
            order: ARIMA模型的(p,d,q)参数，如果为None则自动选择
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.is_trained = False
        self.best_order = None
        
    def _check_stationarity(self, timeseries: np.ndarray) -> bool:
        """检查时间序列的平稳性"""
        result = adfuller(timeseries)
        p_value = result[1]
        return p_value < 0.05  # p值小于0.05认为是平稳的
    
    def _difference_series(self, series: np.ndarray, d: int = 1) -> np.ndarray:
        """对序列进行差分"""
        for _ in range(d):
            series = np.diff(series)
        return series
    
    def _find_best_order(self, timeseries: np.ndarray, max_p: int = 5, 
                        max_d: int = 2, max_q: int = 5) -> Tuple[int, int, int]:
        """
        自动选择最佳的ARIMA参数
        
        Args:
            timeseries: 时间序列数据
            max_p: p的最大值
            max_d: d的最大值  
            max_q: q的最大值
            
        Returns:
            最佳的(p,d,q)参数组合
        """
        best_aic = float('inf')
        best_order = (0, 0, 0)
        
        print("正在搜索最佳ARIMA参数...")
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(timeseries, order=(p, d, q))
                        fitted_model = model.fit()
                        aic = fitted_model.aic
                        
                        if aic < best_aic:
                            best_aic = aic
                            best_order = (p, d, q)
                            
                    except Exception:
                        continue
        
        print(f"最佳参数: ARIMA{best_order}, AIC: {best_aic:.2f}")
        return best_order
    
    def train(self, numbers: np.ndarray) -> Dict:
        """
        训练ARIMA模型
        
        Args:
            numbers: 历史开奖号码数组
            
        Returns:
            训练结果信息
        """
        print("开始训练ARIMA模型...")
        
        # 检查平稳性
        is_stationary = self._check_stationarity(numbers)
        print(f"原序列是否平稳: {is_stationary}")
        
        # 如果没有指定参数，自动选择最佳参数
        if self.order is None:
            self.best_order = self._find_best_order(numbers)
            self.order = self.best_order
        
        try:
            # 训练模型
            self.model = ARIMA(numbers, order=self.order)
            self.fitted_model = self.model.fit()
            self.is_trained = True
            
            print("ARIMA模型训练完成")
            print(self.fitted_model.summary())
            
            # 返回训练信息
            return {
                'order': self.order,
                'aic': self.fitted_model.aic,
                'bic': self.fitted_model.bic,
                'log_likelihood': self.fitted_model.llf,
                'is_stationary': is_stationary
            }
            
        except Exception as e:
            print(f"ARIMA模型训练失败: {e}")
            return None
    
    def predict_next_numbers(self, steps: int = 5) -> List[int]:
        """
        预测下几期的号码
        
        Args:
            steps: 预测步数
            
        Returns:
            预测的号码列表
        """
        if not self.is_trained or self.fitted_model is None:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        try:
            # 进行预测
            forecast = self.fitted_model.forecast(steps=steps)
            
            # 确保预测值在有效范围内
            predictions = []
            for pred in forecast:
                pred = max(0, min(999, round(pred)))
                predictions.append(pred)
            
            return predictions
            
        except Exception as e:
            print(f"预测失败: {e}")
            return []
    
    def predict_with_confidence(self, steps: int = 5, alpha: float = 0.05) -> Dict:
        """
        预测号码及置信区间
        
        Args:
            steps: 预测步数
            alpha: 显著性水平
            
        Returns:
            包含预测值和置信区间的字典
        """
        if not self.is_trained or self.fitted_model is None:
            raise ValueError("模型尚未训练")
        
        try:
            # 获取预测和置信区间
            forecast_result = self.fitted_model.get_forecast(steps=steps)
            forecast = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int(alpha=alpha)
            
            results = {
                'predictions': [],
                'lower_bounds': [],
                'upper_bounds': [],
                'confidence_level': 1 - alpha
            }
            
            for i in range(steps):
                pred = max(0, min(999, round(forecast.iloc[i])))
                lower = max(0, min(999, round(conf_int.iloc[i, 0])))
                upper = max(0, min(999, round(conf_int.iloc[i, 1])))
                
                results['predictions'].append(pred)
                results['lower_bounds'].append(lower)
                results['upper_bounds'].append(upper)
            
            return results
            
        except Exception as e:
            print(f"预测失败: {e}")
            return {}
    
    def get_residual_analysis(self) -> Dict:
        """获取残差分析结果"""
        if not self.is_trained or self.fitted_model is None:
            raise ValueError("模型尚未训练")
        
        residuals = self.fitted_model.resid
        
        # Ljung-Box检验
        ljung_box = acorr_ljungbox(residuals, lags=10, return_df=True)
        
        analysis = {
            'residuals_mean': np.mean(residuals),
            'residuals_std': np.std(residuals),
            'ljung_box_pvalue': ljung_box['lb_pvalue'].iloc[-1],
            'residuals': residuals.tolist()
        }
        
        return analysis
    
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
        
        # 进行样本外预测
        predictions = []
        actual = test_numbers.tolist()
        
        for i in range(len(test_numbers)):
            try:
                pred = self.fitted_model.forecast(steps=1)[0]
                pred = max(0, min(999, round(pred)))
                predictions.append(pred)
                
                # 更新模型（在线学习）
                if i < len(test_numbers) - 1:
                    self.fitted_model = self.fitted_model.append([test_numbers[i]])
                    
            except Exception:
                predictions.append(0)
        
        # 计算评估指标
        mae = np.mean(np.abs(np.array(actual) - np.array(predictions)))
        mse = np.mean((np.array(actual) - np.array(predictions)) ** 2)
        rmse = np.sqrt(mse)
        
        # 计算准确率
        accuracy_10 = np.mean(np.abs(np.array(actual) - np.array(predictions)) <= 10)
        accuracy_50 = np.mean(np.abs(np.array(actual) - np.array(predictions)) <= 50)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'accuracy_within_10': accuracy_10,
            'accuracy_within_50': accuracy_50,
            'predictions': predictions,
            'actual': actual
        }
    
    def save_model(self, model_path: str = 'models/arima_model.pkl'):
        """保存模型"""
        if self.fitted_model is not None:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump({
                'fitted_model': self.fitted_model,
                'order': self.order,
                'is_trained': self.is_trained
            }, model_path)
            print(f"ARIMA模型已保存到: {model_path}")
    
    def load_model(self, model_path: str = 'models/arima_model.pkl'):
        """加载模型"""
        try:
            model_data = joblib.load(model_path)
            self.fitted_model = model_data['fitted_model']
            self.order = model_data['order']
            self.is_trained = model_data['is_trained']
            print("ARIMA模型加载成功")
        except Exception as e:
            print(f"ARIMA模型加载失败: {e}")
    
    def plot_diagnostics(self, figsize: Tuple[int, int] = (15, 10)):
        """绘制模型诊断图"""
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 残差图
        residuals = self.fitted_model.resid
        axes[0, 0].plot(residuals)
        axes[0, 0].set_title('残差图')
        axes[0, 0].set_xlabel('时间')
        axes[0, 0].set_ylabel('残差')
        
        # 残差直方图
        axes[0, 1].hist(residuals, bins=30, alpha=0.7)
        axes[0, 1].set_title('残差分布')
        axes[0, 1].set_xlabel('残差值')
        axes[0, 1].set_ylabel('频数')
        
        # ACF图
        plot_acf(residuals, ax=axes[1, 0], lags=20)
        axes[1, 0].set_title('残差自相关函数')
        
        # Q-Q图
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title('Q-Q图')
        
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    # 测试ARIMA模型
    from ..data_processor import LotteryDataProcessor
    
    # 加载数据
    processor = LotteryDataProcessor()
    data = processor.clean_data()
    numbers = data['开奖号码'].values
    
    print(f"数据大小: {len(numbers)}")
    
    # 创建和训练模型
    arima_predictor = ARIMALotteryPredictor()
    
    # 使用前80%的数据训练
    train_size = int(len(numbers) * 0.8)
    train_numbers = numbers[:train_size]
    test_numbers = numbers[train_size:]
    
    print("开始训练ARIMA模型...")
    train_info = arima_predictor.train(train_numbers)
    
    if train_info:
        # 预测
        predictions = arima_predictor.predict_next_numbers(5)
        print(f"预测的下5期号码: {predictions}")
        
        # 带置信区间的预测
        conf_predictions = arima_predictor.predict_with_confidence(5)
        print("带置信区间的预测:")
        for i, (pred, lower, upper) in enumerate(zip(
            conf_predictions['predictions'],
            conf_predictions['lower_bounds'], 
            conf_predictions['upper_bounds']
        )):
            print(f"第{i+1}期: {pred:03d} [{lower:03d}, {upper:03d}]")
        
        # 评估模型
        evaluation = arima_predictor.evaluate_model(test_numbers[:10])
        print(f"模型评估结果: {evaluation}")
        
        # 保存模型
        arima_predictor.save_model()
