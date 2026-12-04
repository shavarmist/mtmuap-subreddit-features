# Subreddit Features & Political Compass

![](docs/compass.png)

This project aims to arrange subreddits on the political compass based on their user base's political opinions using methods from data analysis on a dataset of subreddit posting correlations.

A statistical test is applied to raw correlation data to produce an incomlete k-weakly balanced signed network. Using stochastic gradient descent, feature vectors are fitted to the obtained network.

On those feature vectors and select few subreddits, an affine model is fitted with linear regression to map feature vectors onto the political compass.

Detailed technical report (in Croatian): [docs/tech\_report.pdf](docs/tech_report.pdf)

