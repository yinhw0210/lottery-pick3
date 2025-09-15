"""
系统功能测试脚本
验证各个模块的基本功能
"""

import os
import sys
import traceback

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

def test_data_processing():
    """测试数据处理模块"""
    print("🔍 测试数据处理模块...")
    try:
        from src.data_processor import LotteryDataProcessor
        
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        
        assert len(data) > 0, "数据为空"
        assert '开奖号码' in data.columns, "缺少开奖号码列"
        assert '百位' in data.columns, "缺少百位列"
        assert '十位' in data.columns, "缺少十位列"
        assert '个位' in data.columns, "缺少个位列"
        
        summary = processor.get_data_summary()
        assert 'total_records' in summary, "缺少统计信息"
        
        print(f"✅ 数据处理模块测试通过 - 共{len(data)}条记录")
        return True
        
    except Exception as e:
        print(f"❌ 数据处理模块测试失败: {e}")
        traceback.print_exc()
        return False


def test_frequency_model():
    """测试频率分析模型"""
    print("🔍 测试频率分析模型...")
    try:
        from src.data_processor import LotteryDataProcessor
        from src.models.frequency_model import FrequencyLotteryPredictor
        
        # 准备数据
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        
        # 训练模型
        model = FrequencyLotteryPredictor()
        model.train(data)
        
        # 测试预测
        recent_number = data['开奖号码'].iloc[-1]
        result = model.comprehensive_predict(recent_number, data)

        assert isinstance(result, dict), "预测结果应为字典"
        assert 'hot_cold_analysis' in result, "缺少热冷分析"
        assert 'hot_numbers' in result['hot_cold_analysis'], "缺少热门号码"
        
        print("✅ 频率分析模型测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 频率分析模型测试失败: {e}")
        traceback.print_exc()
        return False


def test_markov_model():
    """测试马尔可夫链模型"""
    print("🔍 测试马尔可夫链模型...")
    try:
        from src.data_processor import LotteryDataProcessor
        from src.models.markov_model import MarkovLotteryPredictor
        
        # 准备数据
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        numbers = data['开奖号码'].values
        
        # 训练模型
        model = MarkovLotteryPredictor(order=2)
        model.train(numbers)
        
        # 测试预测
        recent_numbers = numbers[-5:]
        result = model.predict_with_confidence(recent_numbers, 100)

        assert isinstance(result, dict), "预测结果应为字典"
        assert 'predictions' in result, "缺少预测结果"
        assert len(result['predictions']) > 0, "预测结果为空"
        assert isinstance(result['predictions'][0], tuple), "预测结果格式错误"
        
        print("✅ 马尔可夫链模型测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 马尔可夫链模型测试失败: {e}")
        traceback.print_exc()
        return False


def test_model_persistence():
    """测试模型保存和加载"""
    print("🔍 测试模型保存和加载...")
    try:
        from src.data_processor import LotteryDataProcessor
        from src.models.frequency_model import FrequencyLotteryPredictor
        import tempfile
        import os
        
        # 准备数据
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        
        # 训练并保存模型
        model1 = FrequencyLotteryPredictor()
        model1.train(data)
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name
        
        model1.save_model(temp_path)
        
        # 加载模型
        model2 = FrequencyLotteryPredictor()
        model2.load_model(temp_path)
        
        # 清理临时文件
        os.unlink(temp_path)
        
        print("✅ 模型保存和加载测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 模型保存和加载测试失败: {e}")
        traceback.print_exc()
        return False


def test_web_components():
    """测试Web组件"""
    print("🔍 测试Web组件...")
    try:
        from src.data_processor import LotteryDataProcessor
        
        # 测试数据加载
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        
        # 测试图表创建函数（不实际渲染）
        import plotly.express as px
        
        # 测试时间序列图
        fig_time = px.line(
            data.tail(50), 
            x='开奖日期_clean', 
            y='开奖号码',
            title='开奖号码趋势'
        )
        assert fig_time is not None, "时间序列图创建失败"
        
        # 测试频率分布图
        number_freq = data['开奖号码'].value_counts().head(10)
        fig_freq = px.bar(
            x=number_freq.index,
            y=number_freq.values,
            title='号码频率分布'
        )
        assert fig_freq is not None, "频率分布图创建失败"
        
        print("✅ Web组件测试通过")
        return True
        
    except Exception as e:
        print(f"❌ Web组件测试失败: {e}")
        traceback.print_exc()
        return False


def test_prediction_pipeline():
    """测试完整预测流程"""
    print("🔍 测试完整预测流程...")
    try:
        from src.data_processor import LotteryDataProcessor
        from src.models.frequency_model import FrequencyLotteryPredictor
        from src.models.markov_model import MarkovLotteryPredictor
        
        # 数据准备
        processor = LotteryDataProcessor()
        data = processor.clean_data()
        
        # 训练模型
        freq_model = FrequencyLotteryPredictor()
        freq_model.train(data)
        
        markov_model = MarkovLotteryPredictor(order=2)
        markov_model.train(data['开奖号码'].values)
        
        # 预测
        recent_number = data['开奖号码'].iloc[-1]
        recent_numbers = data['开奖号码'].values[-5:]

        freq_result = freq_model.comprehensive_predict(recent_number, data)
        markov_result = markov_model.predict_with_confidence(recent_numbers, 100)

        # 简单集成
        all_predictions = {}

        if 'hot_cold_analysis' in freq_result and 'hot_numbers' in freq_result['hot_cold_analysis']:
            for num in freq_result['hot_cold_analysis']['hot_numbers'][:5]:
                all_predictions[num] = all_predictions.get(num, 0) + 0.6

        if 'predictions' in markov_result:
            for num, conf in markov_result['predictions'][:5]:
                all_predictions[num] = all_predictions.get(num, 0) + 0.4 * conf

        ensemble_result = sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
        
        assert len(ensemble_result) > 0, "集成预测结果为空"
        
        print("✅ 完整预测流程测试通过")
        print(f"   集成预测前5名: {[f'{num:03d}' for num, _ in ensemble_result[:5]]}")
        return True
        
    except Exception as e:
        print(f"❌ 完整预测流程测试失败: {e}")
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("=" * 60)
    print("🧪 彩票预测系统功能测试")
    print("=" * 60)
    
    tests = [
        test_data_processing,
        test_frequency_model,
        test_markov_model,
        test_model_persistence,
        test_web_components,
        test_prediction_pipeline
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ 测试异常: {e}")
        print()
    
    print("=" * 60)
    print(f"📊 测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！系统功能正常")
    else:
        print("⚠️ 部分测试失败，请检查相关模块")
    
    print("=" * 60)
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
