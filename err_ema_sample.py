import yfinance as yf
import pandas as pd
import os
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

# --- 1. 数据准备 ---
symbol = "NVDA"
file_path = "NVDA_2015_2024.csv"

if not os.path.exists(file_path):
    data = yf.download(symbol, start="2015-01-01", end="2024-12-31", progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.to_csv(file_path)
else:
    data = pd.read_csv(file_path, index_col='Date', parse_dates=True)

# ==========================================
# 关键步骤：制造“未来数据”
# ==========================================
# 我们把“明天的收盘价”向上平移一位，放在“今天”这一行
# 这里的 'Next_Close' 就是作弊码
data['Next_Close'] = data['Close'].shift(-1)

# 删除最后一行因为没有明天的数据了，防止报错
data = data.dropna()

# --- 2. 诚实策略 (EMA 交叉) ---
def EMA(values, n):
    return pd.Series(values).ewm(span=n, adjust=False).mean()

class HonestStrategy(Strategy):
    n1 = 10
    n2 = 22
    def init(self):
        self.ema1 = self.I(EMA, self.data.Close, self.n1)
        self.ema2 = self.I(EMA, self.data.Close, self.n2)
    def next(self):
        if crossover(self.ema1, self.ema2):
            self.buy()
        elif crossover(self.ema2, self.ema1):
            self.position.close()

# --- 3. 作弊策略 (偷看未来) ---
class CheatingStrategy(Strategy):
    def init(self):
        # 不需要指标，我有水晶球
        pass

    def next(self):
        # 这里的 [-1] 虽然代表“当前读到的行”
        # 但因为我们在数据预处理时把明天的价格移到了这一行
        # 所以 self.data.Next_Close[-1] 实际上是“明天的收盘价”
        
        current_price = self.data.Close[-1]
        future_price = self.data.Next_Close[-1]

        # 如果 明天会涨
        if future_price > current_price:
            if not self.position.is_long:
                self.buy() # 今天赶紧买入
        
        # 如果 明天会跌
        elif future_price < current_price:
            if self.position.is_long:
                self.position.close() # 今天赶紧跑路

# --- 4. 运行对比 ---

print("====== 正在运行：诚实策略 (EMA) ======")
bt_honest = Backtest(data, HonestStrategy, cash=10000, commission=0.002, exclusive_orders=True)
stats_honest = bt_honest.run()
print(f"最终权益: {stats_honest['Equity Final [$]']:.2f}")
print(f"收益率: {stats_honest['Return [%]']:.2f}%")
print(f"最大回撤: {stats_honest['Max. Drawdown [%]']:.2f}%")

print("\n" + "="*30 + "\n")

print("====== 正在运行：作弊策略 (偷看未来) ======")
bt_cheat = Backtest(data, CheatingStrategy, cash=10000, commission=0.002, exclusive_orders=True)
stats_cheat = bt_cheat.run()
print(f"最终权益: {stats_cheat['Equity Final [$]']:.2f}")
print(f"收益率: {stats_cheat['Return [%]']:.2f}%")
print(f"最大回撤: {stats_cheat['Max. Drawdown [%]']:.2f}%")

# 画出作弊者的图表，让你看看什么叫完美的资金曲线
bt_cheat.plot(filename='cheat_mode.html')