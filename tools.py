from crewai.tools import tool

from ml_models import predict_conflict, predict_emotion


@tool("Analyze Emotional Timeline")
def analyze_emotional_timeline(conversation: str) -> str:
    """Estimate emotion and flag potentially offensive wording in each nonempty message.

    Use one line per message in the form ``Speaker: message``.
    """
    timeline_lines = []
    for raw in conversation.splitlines():
        if ":" in raw:
            speaker, text = raw.split(":", 1)
            speaker = speaker.strip() or "Unknown"
        else:
            speaker, text = "Unknown", raw
        text = text.strip()
        if not text:
            continue
        emotion = predict_emotion(text)
        communication = predict_conflict(text)
        timeline_lines.append(
            f"[{speaker}] said '{text}' -> Emotion: {emotion} | Communication: {communication}"
        )

    return "\n".join(timeline_lines)
