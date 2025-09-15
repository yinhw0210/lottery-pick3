# 彩票号码预测系统

基于机器学习和时间序列分析的彩票号码预测系统，使用多种算法分析历史开奖数据并预测未来可能的中奖号码。

## 功能特点

1. **数据可视化** - 展示开奖日期和号码的趋势图表
2. **多算法预测** - 使用LSTM、ARIMA、频率分析、马尔可夫链等算法
3. **概率分析** - 提供5个最可能的中奖号码及其概率
4. **Web界面** - 友好的用户界面，支持实时预测

## 算法说明

### 1. LSTM神经网络
- 适合处理时间序列数据
- 能够捕捉长期依赖关系
- 对序列模式有较强的学习能力

### 2. ARIMA时间序列模型
- 经典的时间序列预测方法
- 适合有趋势和季节性的数据
- 统计学基础扎实

### 3. 频率统计分析
- 分析历史号码出现频率
- 识别热号和冷号
- 基于概率统计理论

### 4. 马尔可夫链
- 基于状态转移概率
- 考虑号码之间的关联性
- 适合短期预测

### 5. 集成学习
- 结合多个模型的预测结果
- 提高预测准确性
- 降低单一模型的风险

## 项目结构

```
lottery_prediction/
├── data/                   # 数据文件
├── src/                    # 源代码
│   ├── data_processor.py   # 数据处理模块
│   ├── models/             # 预测模型
│   │   ├── lstm_model.py   # LSTM模型
│   │   ├── arima_model.py  # ARIMA模型
│   │   ├── frequency_model.py # 频率分析
│   │   └── markov_model.py # 马尔可夫链
│   ├── web/                # Web界面
│   │   ├── app.py          # 主应用
│   │   └── templates/      # HTML模板
│   └── utils/              # 工具函数
├── models/                 # 训练好的模型
├── static/                 # 静态文件
└── requirements.txt        # 依赖包

```

## 安装和运行

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 运行Web应用：
```bash
streamlit run src/web/app.py
```

## 注意事项

⚠️ **重要声明**：本系统仅用于学习和研究目的，彩票开奖具有随机性，任何预测算法都无法保证准确性。请理性对待，不要用于实际投注。

## 技术栈

- Python 3.8+
- TensorFlow/Keras (LSTM)
- Statsmodels (ARIMA)
- Pandas/NumPy (数据处理)
- Streamlit (Web界面)
- Plotly/Matplotlib (数据可视化)
