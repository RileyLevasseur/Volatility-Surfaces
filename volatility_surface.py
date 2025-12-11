from black_scholes import *
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from time import sleep

def graph_volatility(times, strikes, volatilities, save = True):
    '''
    * x-axis is time to maturity
    * y-axis is strike price
    * z-axis is implied volatility
    '''

    fig = plt.figure()
    ax = fig.add_subplot(projection = '3d')
    ax.plot_trisurf(times, strikes, volatilities, cmap='inferno')
    ax.set_xlabel('Time to Maturity (Years)')
    ax.set_ylabel('Strike Price')
    ax.set_zlabel('Implied Volatility')

    if save == True:
        # Changes the viewpoint to give a more comprehensive view
        ax.view_init(elev = 20, azim = 25)

        # Makes the background transparent
        fig.patch.set_alpha(0)

        # Removes the gray box that the graph would otherwise be in
        ax.xaxis.set_pane_color((1, 1, 1, 0))
        ax.yaxis.set_pane_color((1, 1, 1, 0))
        ax.zaxis.set_pane_color((1, 1, 1, 0))

        plt.savefig("surface.png", transparent = True)
    else:
        plt.show()

# Gathers strike, time to maturity, and implied volatility data in lists for graphing
def get_option_data(stock_price, rf_rate, ticker, option_type, time = 0, volatility_filter = 1.0):
    stock = yf.Ticker(ticker)
    expiration_dates = stock.options

    strikes = []
    times = []
    volatilities = []

    for date in expiration_dates:
        chain = stock.option_chain(date)
        sleep(0.5) # Trying not to DDoS Yahoo

        # In hindsight, doesn't matter since call and put options have the same IV
        data = None
        if option_type == 'call':
            data = chain.calls
        elif option_type == 'put':
            data = chain.puts
        
        # Uses same logic as within black_scholes to calculate time to maturity
        if time == 0:
            time_to_maturity = pd.to_datetime(date) - pd.to_datetime('today')
        else:
            time_to_maturity = pd.to_datetime(date) - pd.to_datetime(time)

        time_to_maturity = time_to_maturity.days / 365

        if time_to_maturity > (14 / 365): # Skips options that expire in the next two weeks
            for index, row in data.iterrows():
                # Get strike data of the specific option
                strike = row['strike']

                # Get market value
                price = row['lastPrice']

                # Just found out that yfinance has it's own implied volatility...
                # BUT I think mine is more accurate?
                # It seems like there's uses an arbitrary rf rate (sometimes just 0%)
                implied_volatility = calc_implied_volatility(stock_price, rf_rate, price, ticker, strike, date, option_type)
                
                # Volatility filter is set to 100% since most stocks won't go above that
                # Stocks that do are usually deep ITM/OTM, which aren't very helpful for this
                # Apparently == float('nan') doesn't work, updated to use numpy

                # Sets bounds for moneyness to keep the stock price within 60 - 140% of stock price
                # Moneyness relates strike price to the stock price 
                lower_bound = stock_price * 0.6
                upper_bound = stock_price * 1.4

                if (not np.isnan(implied_volatility) and implied_volatility < volatility_filter and lower_bound < strike < upper_bound):
                    strikes.append(strike)
                    times.append(time_to_maturity)
                    volatilities.append(implied_volatility)

    return times, strikes, volatilities


if __name__ == "__main__":
    ticker = 'ORCL'
    option_type = 'call'
    stock_price = yf.Ticker(ticker).info['regularMarketPrice']
    
    # ^IRX is the ticker for a 13 week treasury bill
    # Its value is a good risk-free rate estimate
    # Divided by 100 to put it in decimal form
    rf_rate = yf.Ticker("^IRX").info['previousClose'] / 100

    times, strikes, volatilities = get_option_data(stock_price, rf_rate, ticker, option_type, volatility_filter=0.5)
    print(f"Datapoints: {len(strikes)}")
    print(f"Stock Price: ${stock_price}")
    graph_volatility(times, strikes, volatilities, save = False)

    '''target_date = '2026-01-03'
    ticker = 'SPY'
    strike_price = 700
    option_type = 'call'

    market_price, expiration_date = get_market_value(ticker, target_date, strike_price, option_type)
    if market_price is None:
        print("No option found.")
    else:
        print(f"Market Price: {market_price}")
        print(f"Expiration Date: {expiration_date}")

        volatility = calc_implied_volatility(market_price, ticker, strike_price, expiration_date, option_type)
        print(f"Implied Volatility: {volatility}")'''