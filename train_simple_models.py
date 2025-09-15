"""
简化版模型训练脚本
只训练不依赖TensorFlow的模型
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from src.data_processor import LotteryDataProcessor
from src.models.frequency_model import FrequencyLotteryPredictor
from src.models.markov_model import MarkovLotteryPredictor


def main():
    """主训练函数"""
    print("=" * 60)
    print("彩票预测模型训练系统 (简化版)")
    print("=" * 60)
    
    # 创建必要的目录
    os.makedirs('models', exist_ok=True)
    
    # 1. 加载和处理数据
    print("\n1. 加载和处理数据...")
    try:
        processor = LotteryDataProcessor()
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
    
    # 3. 训练频率分析模型
    print("\n3. 训练频率分析模型...")
    try:
        freq_model = FrequencyLotteryPredictor()
        freq_model.train(train_data)
        freq_model.save_model('models/frequency_model.pkl')
        print("✅ 频率分析模型训练完成")

        # 测试预测
        recent_number = train_data['开奖号码'].values[-1]
        predictions = freq_model.comprehensive_predict(recent_number, train_data)
        print(f"   测试预测: 频率分析完成")

    except Exception as e:
        print(f"❌ 频率分析模型训练失败: {e}")

    # 4. 训练马尔可夫链模型
    print("\n4. 训练马尔可夫链模型...")
    try:
        markov_model = MarkovLotteryPredictor(order=2)
        numbers = train_data['开奖号码'].values
        markov_model.train(numbers)
        markov_model.save_model('models/markov_model.pkl')
        print("✅ 马尔可夫链模型训练完成")

        # 测试预测
        recent_numbers = train_data['开奖号码'].values[-5:]
        result = markov_model.predict_with_confidence(recent_numbers, deterministic=True)
        predictions = result['predictions']
        print(f"   测试预测: {[f'{p[0]:03d}' for p in predictions[:5]]}")

    except Exception as e:
        print(f"❌ 马尔可夫链模型训练失败: {e}")
    
    # 5. 创建简化的集成配置
    print("\n5. 创建集成配置...")
    try:
        import joblib
        
        ensemble_config = {
            'models': ['frequency', 'markov'],
            'weights': {'frequency': 0.6, 'markov': 0.4},
            'trained_at': datetime.now().isoformat(),
            'data_summary': summary
        }
        
        joblib.dump(ensemble_config, 'models/ensemble_config.pkl')
        print("✅ 集成配置保存完成")
        
    except Exception as e:
        print(f"❌ 集成配置保存失败: {e}")
    
    # 6. 测试预测功能
    print("\n6. 测试预测功能...")
    try:
        # 加载模型
        freq_model = FrequencyLotteryPredictor()
        freq_model.load_model('models/frequency_model.pkl')
        
        markov_model = MarkovLotteryPredictor()
        markov_model.load_model('models/markov_model.pkl')
        
        # 获取最近数据
        recent_numbers = data['开奖号码'].values[-20:]
        recent_data = data.tail(30)
        
        # 频率分析预测
        recent_number = recent_numbers[-1]
        freq_result = freq_model.comprehensive_predict(recent_number, recent_data)
        print("   频率分析预测:")
        if 'hot_numbers' in freq_result:
            for i, num in enumerate(freq_result['hot_numbers'][:5], 1):
                print(f"      第{i}名: {num:03d}")

        # 马尔可夫链预测
        markov_result = markov_model.predict_with_confidence(recent_numbers[-5:], deterministic=True)
        markov_pred = markov_result['predictions']
        print("   马尔可夫链预测:")
        for i, (num, conf) in enumerate(markov_pred[:5], 1):
            print(f"      第{i}名: {num:03d} (置信度: {conf:.3f})")

        # 简单集成预测
        print("   简单集成预测:")
        ensemble_pred = []
        freq_weight = 0.6
        markov_weight = 0.4

        # 合并预测结果
        all_predictions = {}
        if 'hot_numbers' in freq_result:
            for num in freq_result['hot_numbers'][:10]:
                all_predictions[num] = all_predictions.get(num, 0) + freq_weight

        for num, conf in markov_pred[:10]:
            all_predictions[num] = all_predictions.get(num, 0) + markov_weight * conf

        # 排序并取前5
        sorted_pred = sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
        for i, (num, score) in enumerate(sorted_pred[:5], 1):
            print(f"      第{i}名: {num:03d} (得分: {score:.3f})")
        
    except Exception as e:
        print(f"⚠️ 预测测试失败: {e}")
    
    # 7. 完成
    print("\n" + "=" * 60)
    print("🎉 简化版训练完成!")
    print("=" * 60)
    print("现在可以运行以下命令启动Web应用:")
    print("cd lottery_prediction")
    print("source .venv/bin/activate")
    print("streamlit run src/web/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
