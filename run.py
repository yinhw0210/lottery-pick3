"""
启动脚本
检查环境并启动Web应用
"""

import os
import sys
import subprocess
import importlib.util


def check_dependencies():
    """检查依赖包"""
    required_packages = [
        'pandas', 'numpy', 'streamlit', 'plotly', 
        'tensorflow', 'statsmodels', 'scikit-learn', 'joblib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        if importlib.util.find_spec(package) is None:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n请运行以下命令安装依赖:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ 所有依赖包已安装")
    return True


def check_data():
    """检查数据文件"""
    data_file = 'data/data.xlsx'
    if not os.path.exists(data_file):
        print(f"❌ 数据文件不存在: {data_file}")
        print("请确保data.xlsx文件在data目录中")
        return False
    
    print("✅ 数据文件存在")
    return True


def check_models():
    """检查模型文件"""
    model_files = [
        'models/ensemble_config.pkl',
        'models/frequency_model.pkl'
    ]
    
    missing_models = []
    for model_file in model_files:
        if not os.path.exists(model_file):
            missing_models.append(model_file)
    
    if missing_models:
        print("⚠️ 部分模型文件不存在，需要先训练模型")
        print("缺少的模型文件:")
        for model in missing_models:
            print(f"   - {model}")
        
        choice = input("\n是否现在训练模型? (y/n): ").lower().strip()
        if choice == 'y':
            print("开始训练模型...")
            try:
                subprocess.run([sys.executable, 'train_models.py'], check=True)
                print("✅ 模型训练完成")
                return True
            except subprocess.CalledProcessError as e:
                print(f"❌ 模型训练失败: {e}")
                return False
        else:
            print("⚠️ 没有训练模型，预测功能可能无法使用")
            return True
    
    print("✅ 模型文件存在")
    return True


def start_app():
    """启动Web应用"""
    print("\n🚀 启动Web应用...")
    print("=" * 50)
    print("应用将在浏览器中打开")
    print("如果没有自动打开，请访问: http://localhost:8501")
    print("按 Ctrl+C 停止应用")
    print("=" * 50)
    
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 
            'src/web/app.py', '--server.port=8501'
        ], check=True)
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
    except subprocess.CalledProcessError as e:
        print(f"❌ 应用启动失败: {e}")


def main():
    """主函数"""
    print("🎲 彩票预测系统启动器")
    print("=" * 50)
    
    # 检查当前目录
    if not os.path.exists('src/web/app.py'):
        print("❌ 请在项目根目录运行此脚本")
        print("当前目录应包含 src/web/app.py 文件")
        return
    
    # 检查依赖
    print("1. 检查依赖包...")
    if not check_dependencies():
        return
    
    # 检查数据
    print("\n2. 检查数据文件...")
    if not check_data():
        return
    
    # 检查模型
    print("\n3. 检查模型文件...")
    if not check_models():
        return
    
    # 启动应用
    start_app()


if __name__ == "__main__":
    main()
