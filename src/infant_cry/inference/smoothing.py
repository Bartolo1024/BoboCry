class PredictionSmoother:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.ema = None
        self.candidate = None
        self.count = 0

    def apply(self, prediction):
        result = dict(prediction)
        if result["cry_detected"] is False:
            self.reset()
            return result
        probs = result["probabilities"]
        if not probs:
            return result
        if not self.config.smoothing.enabled:
            return result
        alpha = self.config.smoothing.alpha
        self.ema = (
            dict(probs)
            if self.ema is None
            else {k: alpha * v + (1 - alpha) * self.ema.get(k, v) for k, v in probs.items()}
        )
        label = max(self.ema, key=self.ema.get)
        self.count = self.count + 1 if self.candidate == label else 1
        self.candidate = label
        confidence = self.ema[label]
        uncertain = (
            confidence < self.config.reason_confidence_threshold
            or self.count < self.config.min_consecutive_predictions
        )
        result.update(
            smoothed_probabilities=dict(self.ema),
            confidence=confidence,
            uncertain=uncertain,
            predicted_reason="unknown" if uncertain else label,
            status="uncertain" if uncertain else "ok",
        )
        return result
