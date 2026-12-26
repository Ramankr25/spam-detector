# Spam Message Detector

A command-line tool that classifies a message as **spam** or **ham** (not spam).

## How it works
1. TF-IDF turns each message into numbers based on its words.
2. A Multinomial Naive Bayes model learns which words are typical of spam.
3. 5-fold cross-validation estimates accuracy.

## Run it
```bash
pip install -r requirements.txt
python spam_detector.py
python spam_detector.py "You won a free prize, click now"
```

## Limitations
The dataset is a small, hand-written sample of 40 English messages, for learning only.
The accuracy shown does not reflect real-world performance.

## Future work
- Train on a larger public dataset
- Add Hindi and Hinglish messages
- Build a web interface

## Author
Raman Kumar
