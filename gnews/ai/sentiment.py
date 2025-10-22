# gnews/ai/sentiment.py
from transformers import pipeline

class SentimentAnalyzer:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        """
        Initialize the sentiment analyzer with a lightweight transformer model.
        """
        try:
            self.analyzer = pipeline("sentiment-analysis", model=model_name)
        except Exception as e:
            print(f"Error loading transformer model: {e}")
            self.analyzer = None

    def analyze_sentiment(self, text: str):
        """
        Analyze sentiment of a single text string.
        Returns a dictionary with label (POSITIVE, NEGATIVE) and score.
        """
        if not self.analyzer or not text:
            return {"label": "NEUTRAL", "score": 0.0}
        try:
            result = self.analyzer(text)[0]
            return {"label": result['label'], "score": result['score']}
        except Exception as e:
            return {"label": "ERROR", "score": 0.0, "error": str(e)}

    def analyze_sentiment_batch(self, texts: list):
        """
        Analyze sentiment of a list of texts.
        Returns a list of sentiment dictionaries.
        """
        return [self.analyze_sentiment(text) for text in texts]

# Optional test
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    sample_texts = [
        "Google News API is amazing!",
        "I hate waiting in traffic.",
        "The movie was okay, nothing special."
    ]
    for text in sample_texts:
        print(analyzer.analyze_sentiment(text))
