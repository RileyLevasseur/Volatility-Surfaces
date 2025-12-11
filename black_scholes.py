import numpy as np
import yfinance as yf
from scipy.stats import norm
import pandas as pd
from scipy import optimize

def black_scholes(stock_price, rf_rate, strike_price, volatility, time_of_expiration, time = 0, output_data = False):
    '''
    S = Current stock price
    K = Strike price
    r = Risk-free interest rate
    t = a time in years, with t = 0 representing the present year
    T = time of option expiration
    tao = time to maturity
    N = A normal distribution
    '''

    # To note, 0 < t < T, but t = 0 is standard for finding a current value
    # t can be changed to predict what a fair value should be at some point in the future
    # Both t and T are in 'yyyy-mm-dd' format
    if time == 0:
        time_to_maturity = pd.to_datetime(time_of_expiration) - pd.to_datetime('today')
    else:
        time_to_maturity = pd.to_datetime(time_of_expiration) - pd.to_datetime(time)
    
    # Subtraction returns the time in days, this converts to years
    time_to_maturity = time_to_maturity.days / 365


    if (output_data):
        print(f"Stock Price: ${stock_price}")
        print(f"Strike Price: ${strike_price:.2f}")
        print(f"Time to Expiration: {time_to_maturity} years")
        print(f"Volatility: {volatility * 100}%")
        print(f"Risk-Free Interest Rate: {rf_rate * 100:.4f}%")

    d_1 = calc_d_1(stock_price, strike_price, rf_rate, volatility, time_to_maturity)
    d_2 = calc_d_2(d_1, volatility, time_to_maturity)

    call_price = stock_price * norm.cdf(d_1) - strike_price * np.exp(-1 * rf_rate * time_to_maturity) * norm.cdf(d_2)
    put_price = call_price - stock_price + strike_price * np.exp(-1 * rf_rate * time_to_maturity)
    return call_price, put_price

def calc_d_1(stock_price, strike_price, rf_rate, volatility, time_to_maturity):   
    d_1 = (np.log(stock_price / strike_price) + (rf_rate + (volatility**2 / 2)) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    return d_1

def calc_d_2(d_1, volatility, time_to_maturity):
    d_2 = d_1 - volatility * np.sqrt(time_to_maturity)
    return d_2

def calc_historical_volatility(ticker):
    # Future Note: This is historical/realized volatility, NOT implied volatility
    # Gets the closing values
    data = yf.download(ticker, period = '1y')['Close']

    # Calculate returns (P_t - P_{t-1}) / P_{t-1}
    daily_returns = data.pct_change().dropna()

    # Calculate the daily standard deviation
    standard_deviation = np.std(daily_returns.to_numpy(), ddof=1)

    # Calculate annual standard deviation
    # There are 252 trading days in a year
    volatility = standard_deviation * np.sqrt(252) 
    return volatility    

# Finds the current market call or put value
def get_market_value(ticker, time_to_expiration, strike_price, option_type):
    # type can be "call" or "put"

    # Gets the option chain
    stock = yf.Ticker(ticker)
    stock_price = stock.info['regularMarketPrice']
    expirations = stock.options

    # yfinance returns dates like '2025-12-03'
    target_time_object = pd.to_datetime(time_to_expiration)

    # Sets the current closest date and difference to the first option expiration
    closest_date = expirations[0]
    min_difference = target_time_object - pd.to_datetime(expirations[0])
    
    # Finds the closest option to the target time
    for expiration in expirations[1:]:
        expiration_object = pd.to_datetime(expiration)
        difference = abs(target_time_object - expiration_object)
        if difference < min_difference:
            min_difference = difference
            closest_date = expiration

    chain = stock.option_chain(closest_date)
    if option_type == 'call':
        data = chain.calls
    else:
        data = chain.puts

    row = data[data['strike'] == strike_price]
    market_price = row['lastPrice'].values[0]
    return market_price, closest_date


def calc_implied_volatility(stock_price, rf_rate, market_price, ticker, strike_price, time_of_expiration, option_type, time=0):
    # C(volatility) - C_market = 0
    # C(volatility) is the theoretical value calculated by Black-Scholes
    # C_market is the observed market price
    # "volatility" is the implied volatility that we need to find
    # Black-Scholes is too complex to use algebra to solve this
    # We can use the Bisection Method (which is like Binary Search) to essentially make high and low guesses until we find IV
    # Brent's Method is the industry standard for this

    # Helper function to be used with brentq [f(x)]
    # Embedded within calc_implied_volatiltiy to allow variable access

    def objective_function(volatility):
        # Type can be 'call' or 'put'
        if option_type == "call":
            theoretical_price, _  = black_scholes(stock_price, rf_rate, strike_price, volatility, time_of_expiration, time)
        else:
            _, theoretical_price = black_scholes(stock_price, rf_rate, strike_price, volatility, time_of_expiration, time)
        return theoretical_price - market_price

    # setting volatility within the range 0.1% - 500% since volatility can't be negative and rarely goes about 300-400%
    low = 0.001
    high = 5.0

    # This is essentially guessing the volatiity until market and theoretical price match
    # Try/Except handles errors such as 500% volatility not high enough
    try:
        return optimize.brentq(objective_function, low, high)
    except Exception as e:
        # print(f"Error Calculating Implied Volatility: {e}")
        # This most commonly returns f(a) and f(b) must have different signs due to out-of-range volatilities
        return float("nan")

'''
# Discovered that scipy has a normalize function built in.
# Something was off with this code anyways
def integrand(z):
    return np.exp(-z**2 / 2)

 def normal_distribution(z):
    # "N(x) denotes the standard normal cumulative distribution function"
    # $N(x) = \frac{1}{2\pi} \int_{-\infty}^x e^{\frac{-z^2}{2}} dz$

    integral = integrate.quad(integrand, -np.inf, z)[0]
    distribution = 1 / np.sqrt(2 * np.pi) * integral
    return distribution '''