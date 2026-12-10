<H3>ENTER YOUR NAME: Sabeeha Shaik</H3>
<H3>ENTER YOUR REGISTER NO.: 212223230176</H3>
<H3>DATE: 10/12/2026</H3>
<H1 Align="center">Project Based Experiment<H1>
  
<H3>Objective:<H3>
  
To perform sentiment analysis on tweets using the VADER sentiment analyzer and count the number of occurrences of the name "Justin Bieber" in the extracted Twitter dataset.
  
<H3>Program:</H3>

```python

import nltk
from nltk.corpus import twitter_samples
from nltk.sentiment import SentimentIntensityAnalyzer
import re

nltk.download('twitter_samples')
nltk.download('vader_lexicon')

sid = SentimentIntensityAnalyzer()

positive_tweets = twitter_samples.strings('positive_tweets.json')
negative_tweets = twitter_samples.strings('negative_tweets.json')

all_tweets = positive_tweets + negative_tweets

name_to_count = "Justin"

positive = 0
negative = 0
neutral = 0
name_count = 0

for tweet in all_tweets:
    scores = sid.polarity_scores(tweet)

    if scores['compound'] > 0:
        positive += 1
    elif scores['compound'] < 0:
        negative += 1
    else:
        neutral += 1

    name_count += len(re.findall(r'\b' + re.escape(name_to_count) + r'\b', tweet, re.IGNORECASE))

print("Positive Tweets:", positive)
print("Negative Tweets:", negative)
print("Neutral Tweets:", neutral)
print("Occurrences of 'Justin':", name_count)
```

<H3>Output:</H3>

<img width="527" height="142" alt="image" src="https://github.com/user-attachments/assets/01814fb2-1890-494e-9e36-fb34c0510573" />



<H3>Inference:</H3>

Through this experiment, I learned how to perform sentiment analysis on Twitter data using the VADER sentiment analyzer in Python. I used the NLTK Twitter dataset to classify tweets into positive, negative, and neutral categories based on their sentiment scores. I also used regular expressions to identify and count the occurrences of the name "Justin Bieber" in the extracted tweets. This experiment helped me understand sentiment analysis, text processing, and pattern matching using Python.
