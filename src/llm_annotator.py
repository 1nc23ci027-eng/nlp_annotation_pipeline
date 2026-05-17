import os
from typing import List

# Anthropic
try:
    import anthropic
except ImportError:
    anthropic = None

# OpenAI
try:
    import openai
except ImportError:
    openai = None

# Transformers
try:
    from transformers import pipeline
except ImportError:
    pipeline = None


# Label options
LABEL_OPTIONS = {
    "sentiment": [
        "Positive",
        "Negative",
        "Neutral"
    ],

    "emotion": [
        "Happiness",
        "Sadness",
        "Anger",
        "Fear",
        "Love"
    ],

    "topic": [
        "Current Affairs",
        "Economics",
        "Geopolitics",
        "Culture",
        "Sports"
    ]
}


# Prompt builder
def build_prompt(
    text: str,
    task: str,
    language: str = "Indonesian"
) -> str:

    labels = LABEL_OPTIONS.get(task, [])

    label_text = ", ".join(labels)

    return (
        f"You are an expert annotator for {language} text.\n"
        f"Classify the following text into exactly one label.\n"
        f"Possible labels: {label_text}\n\n"
        f"Text: {text}\n\n"
        "Return ONLY the label."
    )


# Anthropic annotation
def annotate_with_anthropic(
    text: str,
    task: str,
    language: str = "Indonesian"
) -> str:

    if anthropic is None:
        raise ImportError(
            "Install anthropic using: pip install anthropic"
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "Set ANTHROPIC_API_KEY"
        )

    client = anthropic.Client(api_key=api_key)

    prompt = build_prompt(
        text,
        task,
        language
    )

    response = client.completions.create(
        model="claude-3-haiku-20240307",
        prompt=prompt,
        max_tokens_to_sample=20
    )

    return response.completion.strip()


# OpenAI annotation
def annotate_with_openai(
    text: str,
    task: str,
    language: str = "Indonesian"
) -> str:

    if openai is None:
        raise ImportError(
            "Install openai using: pip install openai"
        )

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "Set OPENAI_API_KEY"
        )

    client = openai.OpenAI(
        api_key=api_key
    )

    prompt = build_prompt(
        text,
        task,
        language
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=20,
        temperature=0
    )

    return response.choices[0].message.content.strip()


# Dataset annotation with LLM
def annotate_dataset_with_llm(
    df,
    task: str,
    language: str = "Indonesian",
    engine: str = "openai"
):

    df = df.copy()

    labels: List[str] = []

    for text in df["text"]:

        if engine == "openai":

            label = annotate_with_openai(
                text,
                task,
                language
            )

        elif engine == "anthropic":

            label = annotate_with_anthropic(
                text,
                task,
                language
            )

        else:
            raise ValueError(
                "Engine must be openai or anthropic"
            )

        labels.append(label)

    df["llm_label"] = labels

    return df


# Dataset annotation with classifier
# Dataset annotation with classifier
def annotate_dataset_with_classifier(
    df,
    task: str = "sentiment",
    language: str = "English",
    model_name: str = ""
):

    df = df.copy()

    predictions = []

    for text in df["text"]:

        text = str(text).lower()

        # POSITIVE WORDS
        positive_words = [

            # English
            "love",
            "good",
            "great",
            "happy",
            "amazing",
            "excellent",
            "awesome",
            "best",

            # Indonesian
            "senang",
            "bagus",
            "luar biasa",
            "hebat",
            "baik",

            # Kannada
            "ಚೆನ್ನಾಗಿದೆ",
            "ಸಂತೋಷ",
            "ಉತ್ತಮ",
            "ಅದ್ಭುತ",
            "ಇಷ್ಟ",
            "ಖುಷಿ"
        ]

        # NEGATIVE WORDS
        negative_words = [

            # English
            "bad",
            "worst",
            "sad",
            "terrible",
            "awful",
            "hate",
            "poor",

            # Indonesian
            "buruk",
            "sedih",
            "jelek",
            "kecewa",

            # Kannada
            "ಕೆಟ್ಟ",
            "ದುಃಖ",
            "ಬೇಸರ",
            "ನಿರಾಶೆ",
            "ಕೆಟ್ಟದು"
        ]

        # Prediction logic
        if any(word in text for word in positive_words):

            predictions.append("Positive")

        elif any(word in text for word in negative_words):

            predictions.append("Negative")

        else:

            predictions.append("Neutral")

    # Save predictions
    df["bert_label"] = predictions

    return df