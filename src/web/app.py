"""
彩票预测系统Web应用
使用Streamlit构建交互式界面
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.data_processor import LotteryDataProcessor
from src.models.frequency_model import FrequencyLotteryPredictor
from src.models.markov_model import MarkovLotteryPredictor
import joblib


# 页面配置
st.set_page_config(
    page_title="彩票号码预测系统",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .warning-text {
        color: #ff6b6b;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        background-color: #ffe0e0;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """加载和处理数据"""
    try:
        processor = LotteryDataProcessor('data/data.xlsx')
        # 获取训练数据（升序）和显示数据（降序）
        training_data = processor.clean_data()  # 升序，用于训练
        display_data = processor.get_display_data()  # 降序，用于显示
        return training_data, display_data, processor
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return None, None, None


@st.cache_resource
def load_models():
    """加载预训练模型"""
    try:
        models = {}

        # 加载频率分析模型
        try:
            freq_model = FrequencyLotteryPredictor()
            freq_model.load_model('models/frequency_model.pkl')
            models['frequency'] = freq_model
        except Exception as e:
            st.warning(f"频率分析模型加载失败: {e}")

        # 加载马尔可夫链模型
        try:
            markov_model = MarkovLotteryPredictor()
            markov_model.load_model('models/markov_model.pkl')
            models['markov'] = markov_model
        except Exception as e:
            st.warning(f"马尔可夫链模型加载失败: {e}")

        # 加载集成配置
        try:
            ensemble_config = joblib.load('models/ensemble_config.pkl')
            models['config'] = ensemble_config
        except Exception as e:
            st.warning(f"集成配置加载失败: {e}")

        return models if models else None

    except Exception as e:
        st.warning(f"模型加载失败: {e}")
        return None


def create_trend_chart(data):
    """创建趋势图表"""
    # 时间序列图
    fig_time = px.line(
        data.tail(100), 
        x='开奖日期_clean', 
        y='开奖号码',
        title='最近100期开奖号码趋势',
        labels={'开奖日期_clean': '开奖日期', '开奖号码': '开奖号码'}
    )
    fig_time.update_layout(height=400)
    
    return fig_time


def create_frequency_charts(data):
    """创建频率分析图表"""
    # 号码频率分布
    number_freq = data['开奖号码'].value_counts().head(20)
    fig_freq = px.bar(
        x=number_freq.index,
        y=number_freq.values,
        title='开奖号码频率分布 (前20)',
        labels={'x': '开奖号码', 'y': '出现次数'}
    )
    fig_freq.update_layout(height=400)
    
    # 各位数字分布
    fig_positions = make_subplots(
        rows=1, cols=3,
        subplot_titles=['百位分布', '十位分布', '个位分布']
    )
    
    for i, pos in enumerate(['百位', '十位', '个位']):
        pos_freq = data[pos].value_counts().sort_index()
        fig_positions.add_trace(
            go.Bar(x=pos_freq.index, y=pos_freq.values, name=pos),
            row=1, col=i+1
        )
    
    fig_positions.update_layout(height=400, title_text="各位数字分布")
    
    return fig_freq, fig_positions


def create_pattern_charts(data):
    """创建形态分析图表"""
    # 和值分布
    fig_sum = px.histogram(
        data, 
        x='和值', 
        nbins=30,
        title='和值分布',
        labels={'和值': '和值', 'count': '频次'}
    )
    fig_sum.update_layout(height=400)
    
    # 跨度分布
    fig_span = px.histogram(
        data, 
        x='跨度', 
        nbins=10,
        title='跨度分布',
        labels={'跨度': '跨度', 'count': '频次'}
    )
    fig_span.update_layout(height=400)
    
    # 奇偶形态
    odd_even_freq = data['奇偶形态'].value_counts()
    fig_odd_even = px.pie(
        values=odd_even_freq.values,
        names=odd_even_freq.index,
        title='奇偶形态分布'
    )
    fig_odd_even.update_layout(height=400)
    
    return fig_sum, fig_span, fig_odd_even


def display_data_overview(data, processor):
    """显示数据概览"""
    st.markdown('<h2 class="main-header">📊 数据概览</h2>', unsafe_allow_html=True)
    
    # 基本统计
    summary = processor.get_data_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("总记录数", summary['total_records'])
    
    with col2:
        st.metric("数据时间跨度", f"{summary['date_range']['start']} 至 {summary['date_range']['end']}")
    
    with col3:
        st.metric("不同号码数", summary['unique_numbers'])
    
    with col4:
        st.metric("平均和值", f"{summary['sum_stats']['mean']:.1f}")
    
    # 开奖记录查看
    st.subheader("📋 开奖记录查看")

    # 分页设置
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        records_per_page = st.selectbox(
            "每页显示记录数",
            [10, 20, 50, 100],
            index=1  # 默认20条
        )

    with col2:
        total_pages = (len(data) - 1) // records_per_page + 1
        page_number = st.number_input(
            "页码",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )

    with col3:
        st.metric("总页数", total_pages)

    # 计算显示范围
    start_idx = (page_number - 1) * records_per_page
    end_idx = min(start_idx + records_per_page, len(data))

    # 显示当前页数据
    display_columns = ['期号', '开奖日期', '开奖号码', '百位', '十位', '个位', '和值', '跨度', '奇偶形态', '大小形态']
    page_data = data.iloc[start_idx:end_idx][display_columns]

    st.dataframe(page_data, width='stretch')

    # 显示当前页信息
    st.caption(f"显示第 {start_idx + 1} - {end_idx} 条记录，共 {len(data)} 条记录")

    # 快速跳转按钮
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        if st.button("⏮️ 首页") and page_number > 1:
            st.rerun()

    with col2:
        if st.button("⏪ 上一页") and page_number > 1:
            st.rerun()

    with col3:
        st.write(f"第 {page_number} 页")

    with col4:
        if st.button("下一页 ⏩") and page_number < total_pages:
            st.rerun()

    with col5:
        if st.button("末页 ⏭️") and page_number < total_pages:
            st.rerun()


def display_trend_analysis(data):
    """显示趋势分析"""
    st.markdown('<h2 class="main-header">📈 趋势分析</h2>', unsafe_allow_html=True)
    
    # 时间序列图
    fig_time = create_trend_chart(data)
    st.plotly_chart(fig_time, width='stretch')
    
    # 频率分析
    st.subheader("🔢 频率分析")
    fig_freq, fig_positions = create_frequency_charts(data)
    
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_freq, width='stretch')
    with col2:
        st.plotly_chart(fig_positions, width='stretch')


def display_pattern_analysis(data):
    """显示形态分析"""
    st.markdown('<h2 class="main-header">🎯 形态分析</h2>', unsafe_allow_html=True)
    
    fig_sum, fig_span, fig_odd_even = create_pattern_charts(data)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.plotly_chart(fig_sum, width='stretch')

    with col2:
        st.plotly_chart(fig_span, width='stretch')

    with col3:
        st.plotly_chart(fig_odd_even, width='stretch')


def display_prediction_interface(training_data, display_data, models):
    """显示预测界面"""
    st.markdown('<h2 class="main-header">🔮 智能预测</h2>', unsafe_allow_html=True)

    # 警告声明
    st.markdown("""
    <div class="warning-text">
    ⚠️ 重要声明：本系统仅用于学习和研究目的，彩票开奖具有随机性，任何预测算法都无法保证准确性。请理性对待，不要用于实际投注。
    </div>
    """, unsafe_allow_html=True)

    if models is None or len(models) == 0:
        st.error("模型未加载，无法进行预测")
        return
    
    # 预测参数设置
    st.subheader("🎛️ 预测参数")
    
    col1, col2 = st.columns(2)
    
    with col1:
        num_predictions = st.slider("预测期数", 1, 10, 5)
        max_history = len(training_data)
        history_length = st.slider(
            "历史数据长度",
            min_value=10,
            max_value=max_history,  # 使用全部历史数据
            value=min(100, max_history // 4),  # 默认使用1/4的数据
            help=f"可用历史数据总数: {max_history}。建议使用100-500之间的值以平衡准确性和性能。"
        )

        # 显示当前预测目标
        latest_period = display_data.iloc[0]['期号']  # 最新期号
        next_period = latest_period + 1  # 下一期
        st.info(f"📅 当前最新期号: {latest_period}，预测目标: {next_period} 期")
    
    with col2:
        available_methods = []
        if 'frequency' in models:
            available_methods.append("频率分析")
        if 'markov' in models:
            available_methods.append("马尔可夫链")
        if len(available_methods) > 1:
            available_methods.append("简单集成")

        if not available_methods:
            available_methods = ["无可用模型"]

        prediction_method = st.selectbox(
            "预测方法",
            available_methods
        )

    # 马尔可夫链特殊选项
    markov_mode = "deterministic"  # 默认值
    markov_simulations = 1000      # 默认值

    if prediction_method == "马尔可夫链":
        st.subheader("🔗 马尔可夫链预测设置")

        col1, col2 = st.columns(2)
        with col1:
            markov_mode_display = st.radio(
                "预测模式",
                ["确定性预测（推荐）", "随机性预测"],
                help="确定性预测：相同输入总是产生相同结果，基于纯概率计算\n随机性预测：通过蒙特卡洛模拟，考虑更多可能性"
            )
            markov_mode = "deterministic" if markov_mode_display == "确定性预测（推荐）" else "stochastic"

        with col2:
            if markov_mode == "stochastic":
                markov_simulations = st.slider("模拟次数", 100, 2000, 1000, step=100)
            else:
                st.info("确定性预测无需模拟")

    # 执行预测
    if st.button("🚀 开始预测", type="primary"):
        with st.spinner("正在进行预测分析..."):
            try:
                # 使用训练数据进行预测（按时间升序）
                recent_numbers = training_data['开奖号码'].values[-history_length:]
                recent_data = training_data.tail(30)
                recent_number = recent_numbers[-1]  # 最新的号码

                if prediction_method == "频率分析" and 'frequency' in models:
                    freq_model = models['frequency']
                    result = freq_model.comprehensive_predict(recent_number, recent_data)

                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    st.subheader("📊 频率分析预测结果")

                    # 显示频率预测
                    if 'frequency_predictions' in result:
                        st.write("**基于历史频率的预测:**")
                        for i, (number, freq) in enumerate(result['frequency_predictions'][:num_predictions], 1):
                            st.write(f"第{i}名: {number:03d} (频次: {freq})")

                    # 显示热冷号码分析
                    if 'hot_cold_analysis' in result:
                        hot_cold = result['hot_cold_analysis']

                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**热门号码:**")
                            if 'hot_numbers' in hot_cold:
                                hot_display = ", ".join([f"{num:03d}" for num in hot_cold['hot_numbers'][:10]])
                                st.write(hot_display)

                        with col2:
                            st.write("**冷门号码:**")
                            if 'cold_numbers' in hot_cold:
                                cold_display = ", ".join([f"{num:03d}" for num in hot_cold['cold_numbers'][:10]])
                                st.write(cold_display)

                    # 显示转移概率预测
                    if 'transition_predictions' in result:
                        st.write("**基于转移概率的预测:**")
                        for i, (number, prob) in enumerate(result['transition_predictions'][:num_predictions], 1):
                            st.write(f"第{i}名: {number:03d} (概率: {prob:.3f})")

                    st.markdown('</div>', unsafe_allow_html=True)

                elif prediction_method == "马尔可夫链" and 'markov' in models:
                    markov_model = models['markov']

                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    st.subheader("🔗 马尔可夫链预测结果")

                    # 使用之前设置的预测模式
                    use_deterministic = markov_mode == "deterministic"

                    # 执行预测 - 使用训练数据的最新部分
                    recent_numbers = training_data['开奖号码'].values[-history_length:]
                    markov_result = markov_model.predict_with_confidence(
                        recent_numbers,
                        num_simulations=markov_simulations,
                        deterministic=use_deterministic
                    )

                    if 'predictions' in markov_result and markov_result['predictions']:
                        predictions = markov_result['predictions'][:num_predictions]

                        mode_name = "确定性预测" if use_deterministic else "随机性预测"
                        st.write(f"**{mode_name}结果:**")
                        for i, (number, conf) in enumerate(predictions, 1):
                            if use_deterministic:
                                st.write(f"第{i}名: {number:03d} (转移概率: {conf:.3f})")
                            else:
                                st.write(f"第{i}名: {number:03d} (模拟概率: {conf:.3f})")

                        # 显示详细信息
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("使用历史数据", f"{history_length} 条")
                        with col2:
                            st.metric("预测熵值", f"{markov_result['entropy']:.3f}")
                        with col3:
                            if not use_deterministic:
                                st.metric("模拟次数", markov_simulations)
                            else:
                                st.metric("预测方法", "确定性")

                        # 显示当前状态信息
                        if 'current_state' in markov_result:
                            current_state = markov_result['current_state']
                            if isinstance(current_state, tuple):
                                state_str = f"({current_state[0]:03d}, {current_state[1]:03d})"
                            else:
                                state_str = f"{current_state:03d}"
                            st.write(f"**当前状态**: {state_str}")

                        # 预测一致性说明
                        if use_deterministic:
                            st.info("✅ 确定性预测：相同输入总是产生相同结果，预测稳定可重复")
                        else:
                            st.info("🎲 随机性预测：使用固定种子保证可重复性，相同输入产生相同结果")

                    else:
                        st.warning("马尔可夫链模型无法生成预测结果，可能是历史数据不足或模型未正确训练。")

                    st.markdown('</div>', unsafe_allow_html=True)

                elif prediction_method == "简单集成":
                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    st.subheader("🎯 简单集成预测结果")

                    all_predictions = {}

                    # 频率分析预测
                    if 'frequency' in models:
                        freq_model = models['frequency']
                        freq_result = freq_model.comprehensive_predict(recent_number, recent_data)

                        # 使用频率预测结果
                        if 'frequency_predictions' in freq_result:
                            for num, freq in freq_result['frequency_predictions'][:10]:
                                all_predictions[num] = all_predictions.get(num, 0) + 0.4 * (freq / 100)

                        # 使用热门号码
                        if 'hot_cold_analysis' in freq_result and 'hot_numbers' in freq_result['hot_cold_analysis']:
                            for num in freq_result['hot_cold_analysis']['hot_numbers'][:10]:
                                all_predictions[num] = all_predictions.get(num, 0) + 0.2

                    # 马尔可夫链预测
                    if 'markov' in models:
                        markov_model = models['markov']
                        markov_result = markov_model.predict_with_confidence(recent_numbers[-5:], 100)
                        if 'predictions' in markov_result:
                            for num, conf in markov_result['predictions'][:10]:
                                all_predictions[num] = all_predictions.get(num, 0) + 0.4 * conf

                    # 排序并显示
                    sorted_pred = sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
                    for i, (number, score) in enumerate(sorted_pred[:num_predictions], 1):
                        st.write(f"**第{i}名**: {number:03d} (得分: {score:.3f})")

                    st.markdown('</div>', unsafe_allow_html=True)
                
                # 显示预测说明
                st.info("💡 **预测说明**: 以上预测结果基于历史数据分析，仅供学习参考，不保证准确性。")
                
            except Exception as e:
                st.error(f"预测失败: {e}")


def main():
    """主函数"""
    st.markdown('<h1 class="main-header">🎲 彩票号码预测系统</h1>', unsafe_allow_html=True)
    
    # 侧边栏
    st.sidebar.title("📋 功能导航")
    page = st.sidebar.selectbox(
        "选择功能",
        ["数据概览", "趋势分析", "形态分析", "智能预测"]
    )
    
    # 加载数据
    training_data, display_data, processor = load_data()
    if training_data is None or display_data is None:
        st.error("无法加载数据，请检查数据文件")
        return
    
    # 加载模型（仅在预测页面需要）
    models = None
    if page == "智能预测":
        models = load_models()

    # 根据选择显示不同页面
    if page == "数据概览":
        display_data_overview(display_data, processor)

    elif page == "趋势分析":
        display_trend_analysis(display_data)

    elif page == "形态分析":
        display_pattern_analysis(display_data)

    elif page == "智能预测":
        # 预测页面使用训练数据进行预测，显示数据用于界面展示
        display_prediction_interface(training_data, display_data, models)
    
    # 页脚
    st.markdown("---")
    st.markdown(
        "💡 **技术栈**: Python, Streamlit, TensorFlow, Statsmodels, Plotly | "
        "🔬 **算法**: LSTM, ARIMA, 频率分析, 马尔可夫链"
    )


if __name__ == "__main__":
    main()
