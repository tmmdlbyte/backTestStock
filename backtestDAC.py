import yfinance as yf
import pandas as pd

def clean_df(df):
    # 如果是多层索引，去掉第二层（Ticker）
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)
    return df

def backtest_monthly(symbol):
    df = yf.download(symbol, start="2000-01-01", end="2025-01-01")
    df = clean_df(df)

    df = df.resample("M").last()

    df['shares'] = 1000 / df['Close']   # 用 Close 替代 Adj Close
    df['cum_shares'] = df['shares'].cumsum()

    final_price = df['Close'].iloc[-1]
    total_value = df['cum_shares'].iloc[-1] * final_price
    return total_value

def backtest_yearly(symbol):
    df = yf.download(symbol, start="2000-01-01", end="2025-01-01")
    df = clean_df(df)

    df = df.resample("Y").last()

    df['shares'] = 12000 / df['Close']
    df['cum_shares'] = df['shares'].cumsum()

    final_price = df['Close'].iloc[-1]
    total_value = df['cum_shares'].iloc[-1] * final_price
    return total_value
def backtest_halfyear(symbol):
    df = yf.download(symbol, start="2000-01-01", end="2025-01-01")
    df = clean_df(df)

    # 年初买入：取每年的第一个交易日
    jan = df.resample("YE").first()   # YE 的 first() = 当年第一天

    # 六月末买入：取每年的六月最后一个交易日
    june = df[df.index.month == 6].resample("YE").last()

    # 假设每次投入 6000 美元
    jan['shares'] = 6000 / jan['Close']
    june['shares'] = 6000 / june['Close']

    # 合并两次买入
    both = pd.concat([jan[['shares']], june[['shares']]]).sort_index()

    # 累计份额
    both['cum_shares'] = both['shares'].cumsum()

    # 最后价格
    final_price = df['Close'].iloc[-1]

    total_value = both['cum_shares'].iloc[-1] * final_price
    return total_value

print("Monthly DCA QQQ:", backtest_monthly("QQQ"))
print("Yearly  DCA QQQ:", backtest_yearly("QQQ"))
print("halfYearly  DCA QQQ:", backtest_halfyear("QQQ"))
print("Monthly DCA SPY:", backtest_monthly("SPY"))
print("Yearly  DCA SPY:", backtest_yearly("SPY"))
print("halfYearly  DCA SPY:", backtest_halfyear("SPY"))
