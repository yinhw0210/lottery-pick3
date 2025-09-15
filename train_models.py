"""
模型训练脚本
训练所有预测模型并保存
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from src.data_processor import LotteryDataProcessor
from src.models.ensemble_model import EnsembleLotteryPredictor


def main():
    """主训练函数"""
    print("=" * 60)
    print("彩票预测模型训练系统")
    print("=" * 60)
    
    # 创建必要的目录
    os.makedirs('models', exist_ok=True)
    
    # 1. 加载和处理数据
    print("\n1. 加载和处理数据...")
    try:
        processor = LotteryDataProcessor('data/data.xlsx')
        data = processor.clean_data()
        print(f"✅ 数据加载成功，共 {len(data)} 条记录")
        
        # 显示数据摘要
        summary = processor.get_data_summary()
        print(f"   - 时间范围: {summary['date_range']['start']} 至 {summary['date_range']['end']}")
        print(f"   - 不同号码数: {summary['unique_numbers']}")
        print(f"   - 平均和值: {summary['sum_stats']['mean']:.1f}")
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return
    
    # 2. 分割训练和测试数据
    print("\n2. 分割训练和测试数据...")
    train_size = int(len(data) * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    print(f"   - 训练集大小: {len(train_data)}")
    print(f"   - 测试集大小: {len(test_data)}")
    
    # 3. 创建集成模型
    print("\n3. 创建集成模型...")
    ensemble = EnsembleLotteryPredictor()
    
    # 4. 训练所有模型
    print("\n4. 开始训练所有模型...")
    print("   这可能需要几分钟时间，请耐心等待...")
    
    try:
        train_results = ensemble.train_all_models(
            train_data,
            train_lstm=True,
            train_arima=True,
            train_frequency=True,
            train_markov=True
        )
        
        print("\n✅ 模型训练完成!")
        
        # 显示训练结果
        for model_name, result in train_results.items():
            status = result['status']
            if status == 'success':
                print(f"   - {model_name.upper()}: ✅ 训练成功")
            else:
                print(f"   - {model_name.upper()}: ❌ 训练失败 - {result.get('error', '未知错误')}")
        
    except Exception as e:
        print(f"❌ 模型训练失败: {e}")
        return
    
    # 5. 模型评估
    print("\n5. 评估模型性能...")
    try:
        evaluation_results = ensemble.evaluate_ensemble(test_data)
        
        print("   模型评估结果:")
        for model_name, eval_result in evaluation_results.items():
            if 'error' not in eval_result:
                accuracy = eval_result.get('accuracy', 0)
                mae = eval_result.get('mae', 0)
                print(f"   - {model_name.upper()}: 准确率={accuracy:.3f}, MAE={mae:.1f}")
            else:
                print(f"   - {model_name.upper()}: 评估失败")
        
    except Exception as e:
        print(f"⚠️ 模型评估失败: {e}")
    
    # 6. 测试预测功能
    print("\n6. 测试预测功能...")
    try:
        recent_numbers = data['开奖号码'].values[-20:]
        recent_data = data.tail(30)
        
        # 加权集成预测
        weighted_pred = ensemble.weighted_ensemble_prediction(recent_numbers, recent_data, 5)
        print("   加权集成预测结果:")
        for i, (number, prob) in enumerate(weighted_pred, 1):
            print(f"      第{i}名: {number:03d} (概率: {prob:.3f})")
        
        # 投票集成预测
        voting_pred = ensemble.voting_ensemble_prediction(recent_numbers, recent_data, 5)
        print("   投票集成预测结果:")
        for i, (number, votes) in enumerate(voting_pred, 1):
            print(f"      第{i}名: {number:03d} (得票: {votes})")
        
    except Exception as e:
        print(f"⚠️ 预测测试失败: {e}")
    
    # 7. 保存模型
    print("\n7. 保存训练好的模型...")
    try:
        ensemble.save_ensemble('models/')
        print("✅ 模型保存成功!")
        
        # 显示保存的文件
        model_files = [
            'lstm_model.h5', 'lstm_scaler.pkl',
            'arima_model.pkl', 'frequency_model.pkl',
            'markov_model.pkl', 'ensemble_config.pkl'
        ]
        
        print("   保存的模型文件:")
        for file in model_files:
            file_path = f'models/{file}'
            if os.path.exists(file_path):
                size = os.path.getsize(file_path) / 1024  # KB
                print(f"      - {file} ({size:.1f} KB)")
        
    except Exception as e:
        print(f"❌ 模型保存失败: {e}")
        return
    
    # 8. 完成
    print("\n" + "=" * 60)
    print("🎉 训练完成!")
    print("=" * 60)
    print("现在可以运行以下命令启动Web应用:")
    print("cd lottery_prediction")
    print("streamlit run src/web/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
