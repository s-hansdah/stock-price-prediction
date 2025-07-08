# stock-price-prediction

The term stock market refers to several exchanges in which shares of publicly held companies are bought and sold. In simple terms, a stock market is a public market where you can buy and sell shares for publicly listed companies. The stocks, also known as equities, represent ownership in the company. Stock markets help companies to raise capital. It also helps to generate personal wealth. Stock markets serve as an indicator of the state of the economy. It is a widely used source for people to invest money in companies with high growth potential.

Predicting the performance of stock market is a hard task to do. The stock market is known for being volatile, dynamic, and nonlinear. Accurate stock price prediction is extremely challenging because of multiple (macro and micro) factors, such as politics, global economic conditions, unexpected events, a company’s financial performance, and so on.

Since from a decade, artificial intelligence and machine learning is increasingly utilized to help make trading decisions. Stock Price Prediction is based on machine learning that helps you discover the future value of company stock and other financial assets traded on an exchange. The entire idea of predicting stock prices is to gain significant profits.

## Objectives

The objective of stock price prediction is to forecast the future prices of stocks or other financial instruments in order to help investors, traders, and analysts make more informed and accurate investment decisions. The project aim is to:

- **Enable profitable trades** by anticipating price movements, thus maximizing returns and minimizing losses.
- **Support portfolio management** by identifying trends and patterns that can inform strategies for diversification and risk reduction.
- **Assist in market analysis** for both short-term (e.g., day trading) and longer-term investment horizons.
- **Provide actionable insights** for users through analytical tools, often via web applications or trading platforms.
- **Guide regulatory and business decisions** by signaling potential market shifts that may require intervention or strategic adjustments.

Stock price prediction uses various methods—including statistical models, machine learning, and deep learning to analyze historical price data and market indicators, with the ultimate goal of improving investment outcomes and market efficiency.

## Long Short-Term Memory (LSTM)
Long Short-Term Memory (LSTM) is an enhanced version of the Recurrent Neural Network (RNN) designed by Hochreiter and Schmidhuber. LSTMs can capture long-term dependencies in sequential data making them ideal for tasks like language translation, speech recognition and time series forecasting. Unlike traditional RNNs which use a single hidden state passed through time LSTMs introduce a memory cell that holds information over extended periods addressing the challenge of learning long-term dependencies.

### LSTM Architecture
LSTM architectures involves the memory cell which is controlled by three gates:

- **Input gate:** Controls what information is added to the memory cell.
- **Forget gate:** Determines what information is removed from the memory cell.
- **Output gate:** Controls what information is output from the memory cell.

This allows LSTM networks to selectively retain or discard information as it flows through the network which allows them to learn long-term dependencies. The network has a hidden state which is like its short-term memory. This memory is updated using the current input, the previous hidden state and the current state of the memory cell.

## K-Nearest Neighbour Algorithm
K-Nearest Neighbors (KNN) is a supervised machine learning algorithm generally used for classification but can also be used for regression tasks. It works by finding the "*k*" closest data points (neighbors) to a given input and makesa predictions based on the majority class (for classification) or the average value (for regression).

Since KNN makes no assumptions about the underlying data distribution it makes it a non-parametric and instance-based learning method. It is also called a *lazy learner algorithm* because it does not learn from the training set immediately instead it stores the dataset and at the time of classification, it performs an action on the dataset.

### Advantages of KNN Algorithm
- It is simple to implement.
- It is robust to the noisy training data
- It can be more effective if the training data is large.
### Disadvantages of KNN Algorithm
- Always needs to determine the value of K which may be complex some time.
- The computation cost is high because of calculating the distance between the data points for all the training samples.

