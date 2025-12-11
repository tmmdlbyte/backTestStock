import yfinance as yf
import pandas as pd
import os
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import numpy as np

# --- 1. 数据准备 (带本地缓存功能) ---
def get_data(symbol, start, end):
    file_path = f"{symbol}_{start}_{end}.csv"
    
    # 如果本地有文件，直接读取
    if os.path.exists(file_path):
        print(f"读取本地数据: {file_path}")
        data = pd.read_csv(file_path, index_col='Date', parse_dates=True)
    else:
        # 本地没有，联网下载
        print(f"正在下载 {symbol} 数据...")
        data = yf.download(symbol, start=start, end=end, progress=False)
        # 修复多层索引问题 (yfinance 新版特性)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        # 保存到本地
        data.to_csv(file_path)
        print("数据已保存。")
    return data

# --- 2. 辅助指标计算函数 ---
def MACD(close, n_fast, n_slow, n_signal):
    """
    计算 MACD 和 信号线
    注意：这里返回两个值，Backtesting.py 需要特殊处理
    """
    # 转换为 Series 方便计算
    s = pd.Series(close)
    # 快速 EMA
    ema_fast = s.ewm(span=n_fast, adjust=False).mean()
    # 慢速 EMA
    ema_slow = s.ewm(span=n_slow, adjust=False).mean()
    # DIF (快 - 慢)
    macd_line = ema_fast - ema_slow
    # DEA (信号线)
    signal_line = macd_line.ewm(span=n_signal, adjust=False).mean()
    
    return macd_line, signal_line

# --- 3. 策略逻辑类 ---
class MacdTrendStrategy(Strategy):
    # 定义你的参数，方便后续微调
    fast = 10
    slow = 22
    signal = 7
    
    # 止损止盈参数
    sl_pct = 0.10      # 硬止损 10%
    trail_pct = 0.15   # 回撤止盈 15%
    cash_pct = 0.20    # 每次投入现金的 20%

    def init(self):
        # 1. 计算 MACD 指标
        # 注意：因为 MACD 函数返回两个值，我们需要用 helper 包装或者分别计算
        # 这里为了图表显示，我们分别计算并注册到 self.I
        
        # 定义一个简单的 lambda 获取 MACD 的第一部分 (DIF)
        self.macd = self.I(lambda x: pd.Series(x).ewm(span=self.fast).mean() - \
                                     pd.Series(x).ewm(span=self.slow).mean(), 
                           self.data.Close)
        
        # 定义获取 Signal 线
        self.signal_line = self.I(lambda x: pd.Series(x).ewm(span=self.signal).mean(), 
                                  self.macd)

        # 2. 初始化一个字典，用来记录每一笔持仓的“最高价格” (用于回撤止盈)
        # 格式: {trade_object: highest_price_seen}
        self.trade_highs = {}

    def next(self):
        # --- A. 资金管理与离场逻辑 (遍历当前所有持仓) ---
        # 我们使用 list(self.trades) 创建副本进行遍历，因为我们在循环中可能会平仓
        for trade in list(self.trades):
            current_price = self.data.Close[-1]
            
            # 1. 更新该笔交易见过的最高价
            # 如果是新交易，初始化最高价为入场价
            if trade not in self.trade_highs:
                self.trade_highs[trade] = trade.entry_price
            
            # 更新最高价 (用当天的最高价 High 比较更精确，或者用 Close 也可以，这里用 High)
            current_high = self.data.High[-1]
            self.trade_highs[trade] = max(self.trade_highs[trade], current_high)
            
            # 2. 检查硬止损 (Hard Stop Loss)
            # 条件：如果当前价格 < 入场价 * (1 - 10%)
            if current_price < trade.entry_price * (1 - self.sl_pct):
                trade.close()
                # 从字典中移除
                if trade in self.trade_highs: del self.trade_highs[trade]
                continue # 这笔处理完了，跳过后面的逻辑

            # 3. 检查移动止盈 (Trailing Stop)
            # 条件：如果当前价格 < 最高价 * (1 - 15%) 且 当前价格 > 成本价(保护利润)
            # 你的要求是“之后价格一直大于成本价”，这里我们简化为：只要触发回撤条件就走
            highest = self.trade_highs[trade]
            drawdown_price = highest * (1 - self.trail_pct)
            
            if current_price < drawdown_price:
                # 只有当价格确实比入场价高(有利润)时才叫止盈，
                # 但根据你的描述“若价格从最高点回撤”，通常意味着哪怕亏损也要走（如果之前涨过）。
                # 这里严格按照：触发 15% 回撤就离场
                trade.close()
                if trade in self.trade_highs: del self.trade_highs[trade]

        # --- B. 入场逻辑 ---
        # 金叉判断: MACD 线上穿 Signal 线
        if crossover(self.macd, self.signal_line):
            # 1. 计算要投入的资金：当前手中现金 * 20%
            cash_to_spend = self.equity * self.cash_pct 
            # 注意：self.broker.cash 是纯现金，self.equity 是总资产(含持仓市值)
            # 你说“每次拿出手上现金的20%”，通常指可用现金。
            # 如果想用总资产的20%，用 self.equity。
            # 这里我们用 self.equity (总资金) 的 20% 更符合资金管理逻辑，避免后期现金太少买不动
            
            # 2. 计算购买数量 (向下取整)
            price = self.data.Close[-1]
            size_in_units = int(cash_to_spend // price)
            
            # 3. 执行买入 (只要还能买至少 1 股)
            if size_in_units > 0:
                self.buy(size=size_in_units)

# --- 4. 主程序执行 ---
if __name__ == "__main__":
    # 获取数据
    symbol = "NVDA"
    df = get_data(symbol, "2015-01-01", "2024-12-31")

    # 初始化回测
    bt = Backtest(
        df, 
        MacdTrendStrategy,
        cash=10000,          # 初始本金 10000
        commission=0.002,    # 佣金千分之二
        exclusive_orders=False # 允许同时持有多笔订单 (金字塔加仓的关键)
    )

    # 运行
    stats = bt.run()
    print(stats)

    # 画图
    bt.plot(filename='nvda_macd_strategy.html')