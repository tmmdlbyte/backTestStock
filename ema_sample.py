import yfinance as yf
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import os

file_path = "NVDA_2015_2024.csv"

# 判断本地有没有这个文件
if not os.path.exists(file_path):
    print("本地无数据，正在下载...")
    data = yf.download("NVDA", start="2015-01-01", end="2024-12-31", progress=False)
    # 扁平化处理（防报错）
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    # 保存到本地 CSV
    data.to_csv(file_path)
else:
    print("检测到本地数据，正在读取...")
    # 从 CSV 读取，记得要把 Date 列解析为时间格式并设为索引
    data = pd.read_csv(file_path, index_col='Date', parse_dates=True)
    
# --- 第一步：定义 EMA 计算函数 ---
def EMA(values, n):
    """
    使用 Pandas 计算指数移动平均线 (EMA)
    values: 收盘价序列
    n: 周期
    """
    return pd.Series(values).ewm(span=n, adjust=False).mean()

# --- 第二步：编写策略类 ---
class EmaCrossStrategy(Strategy):
    # 定义策略参数，方便后续优化
    n1 = 21
    n2 = 55

    def init(self):
        """
        初始化：预先计算好指标
        self.I 是 backtesting.py 的一个包装器，用于确保指标与数据对齐
        """
        # 计算 EMA21 和 EMA55
        self.ema1 = self.I(EMA, self.data.Close, self.n1)
        self.ema2 = self.I(EMA, self.data.Close, self.n2)

    def next(self):
        """
        循环逻辑：每一天（每根K线）都会执行一次
        """
        # 金叉：EMA21 上穿 EMA55 -> 买入
        if crossover(self.ema1, self.ema2):
            self.buy() # 默认是用当前可用资金最大化买入

        # 死叉：EMA21 下穿 EMA55 -> 卖出（清仓）
        elif crossover(self.ema2, self.ema1):
            self.position.close()



# 某些 yfinance 版本下载的数据是 MultiIndex，需要扁平化处理以防报错
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# --- 第四步：执行回测 ---
bt = Backtest(
    data, 
    EmaCrossStrategy,
    cash=10000,           # 初始本金 10,000
    commission=0.002,     # 佣金设置为千分之二（可选，更贴近真实）
    exclusive_orders=True # 每次操作前自动关闭之前的反向订单（非对冲模式）
)

# 运行回测
stats = bt.run()

# --- 第五步：输出结果 ---
print("--- 回测结果摘要 ---")
print(stats)

# 绘制交互式图表 (会在浏览器中打开一个HTML文件)
bt.plot(filename='nvda_ema_backtest.html')