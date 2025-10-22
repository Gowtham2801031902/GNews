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
        Returns a dictionary with 'sentiment' and 'sentiment_score'.
        """
        if not self.analyzer or not text:
            return {"sentiment": "neutral", "sentiment_score": 0.0}
        try:
            result = self.analyzer(text[:512])[0]
            label = result['label'].lower()
            score = round(float(result['score']), 4)
            return {"sentiment": label, "sentiment_score": score}
        except Exception as e:
            return {"sentiment": "error", "sentiment_score": 0.0, "error": str(e)}

    def analyze_sentiment_batch(self, texts: list):
        """
        Analyze sentiment of a list of texts.
        Returns a list of sentiment dictionaries.
        """
        return [self.analyze_sentiment(text) for text in texts]


# Example usage
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    articles = [
        "Artificial intelligence is revolutionizing technology!",
        "The market crash caused massive losses.",
        "It’s a sunny and calm day."
    ]
    for article in articles:
        result = analyzer.analyze_sentiment(article)
        print(f"Text: {article}")
        print(f"Sentiment: {result['sentiment']} | Score: {result['sentiment_score']}\n")
