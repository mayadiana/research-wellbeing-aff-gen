import csv
import json
from pathlib import Path
from typing import Dict, List

from sklearn.metrics import precision_recall_fscore_support


INITIAL_DATASET: List[Dict[str, str]] = [
    {
        "id": "ex_01",
        "text": "I feel behind on everything today and my head is spinning.",
        "true_emotion": "overwhelmed",
        "predicted_emotion": "overwhelmed",
        "context": "Has mentioned heavy deadlines and late nights for three consecutive days.",
    },
    {
        "id": "ex_02",
        "text": "Finished my tasks earlier than expected and finally had a quiet walk.",
        "true_emotion": "relieved",
        "predicted_emotion": "relieved",
        "context": "Reported high stress earlier in the week; evening check-in.",
    },
    {
        "id": "ex_03",
        "text": "I kept quiet in the meeting again, even though I had a point to make.",
        "true_emotion": "frustrated",
        "predicted_emotion": "sadness",
        "context": "Recurring theme of holding back ideas in group settings.",
    },
    {
        "id": "ex_04",
        "text": "I slept poorly and even small messages feel exhausting to answer.",
        "true_emotion": "exhausted",
        "predicted_emotion": "exhausted",
        "context": "Low energy logged for two days in a row; morning check-in.",
    },
    {
        "id": "ex_05",
        "text": "I keep re-reading the same paragraph without taking anything in.",
        "true_emotion": "overwhelmed",
        "predicted_emotion": "exhausted",
        "context": "Long study session without breaks; afternoon check-in.",
    },
    {
        "id": "ex_06",
        "text": "Had a really encouraging chat with a friend and feel lighter now.",
        "true_emotion": "grateful",
        "predicted_emotion": "grateful",
        "context": "Felt isolated earlier this week; evening check-in.",
    },
    {
        "id": "ex_07",
        "text": "Nothing went terribly wrong today, I just feel flat and disconnected.",
        "true_emotion": "sadness",
        "predicted_emotion": "sadness",
        "context": "Routine weekday with no major events reported.",
    },
    {
        "id": "ex_08",
        "text": "My presentation went smoothly and I am proud I stuck with my prep.",
        "true_emotion": "proud",
        "predicted_emotion": "proud",
        "context": "Pre-presentation anxiety noted yesterday.",
    },
    {
        "id": "ex_09",
        "text": "I snapped a little over a minor delay and now feel guilty about it.",
        "true_emotion": "frustrated",
        "predicted_emotion": "frustrated",
        "context": "High workload and rushed schedule this week.",
    },
    {
        "id": "ex_10",
        "text": "Sitting on the balcony with tea and listening to rain for ten minutes.",
        "true_emotion": "calm",
        "predicted_emotion": "calm",
        "context": "End-of-day wind-down routine.",
    },
    {
        "id": "ex_11",
        "text": "I am worried I will miss a detail even though I checked my list twice.",
        "true_emotion": "anxious",
        "predicted_emotion": "anxious",
        "context": "Perfectionism pattern noted on past assignments.",
    },
    {
        "id": "ex_12",
        "text": "Took a short break away from screens and my shoulders finally dropped.",
        "true_emotion": "relieved",
        "predicted_emotion": "calm",
        "context": "Extended screen time during project work.",
    },
    {
        "id": "ex_13",
        "text": "I feel like I am constantly catching up instead of moving forward.",
        "true_emotion": "overwhelmed",
        "predicted_emotion": "overwhelmed",
        "context": "Back-to-back tasks across the past four days.",
    },
    {
        "id": "ex_14",
        "text": "Someone thanked me for helping organize the group notes today.",
        "true_emotion": "grateful",
        "predicted_emotion": "grateful",
        "context": "Team coordination theme this week.",
    },
    {
        "id": "ex_15",
        "text": "I feel a bit uneasy about tomorrow's schedule, even though it is manageable.",
        "true_emotion": "anxious",
        "predicted_emotion": "anxious",
        "context": "Sunday evening check-in ahead of a busy week.",
    },
    {
        "id": "ex_16",
        "text": "My eyes hurt and my focus is fading fast tonight.",
        "true_emotion": "exhausted",
        "predicted_emotion": "exhausted",
        "context": "Late-night working habit mentioned previously.",
    },
    {
        "id": "ex_17",
        "text": "I finally closed one nagging task that had been sitting on my list.",
        "true_emotion": "proud",
        "predicted_emotion": "relieved",
        "context": "Procrastination noted on this specific task earlier in the week.",
    },
    {
        "id": "ex_18",
        "text": "Today felt steady and unhurried, which is all I needed.",
        "true_emotion": "calm",
        "predicted_emotion": "calm",
        "context": "Recovery day after a demanding weekend.",
    },
]


EMOTION_REFRAMES: Dict[str, str] = {
    "overwhelmed": "Feeling pulled in many directions makes your mind feel crowded; narrowing down to one small, concrete step can ease the pressure.",
    "relieved": "That sense of relief is a sign you can exhale—let yourself enjoy the lighter moment without rushing ahead.",
    "frustrated": "Friction and unmet expectations are draining, yet noticing what felt off gives you clarity for your next small adjustment.",
    "sadness": "A quieter or heavier mood deserves gentle patience rather than self-criticism; small, low-pressure moments are enough right now.",
    "exhausted": "Tiredness lowers your bandwidth, so conserving energy and keeping expectations realistic is a healthy choice today.",
    "grateful": "Pausing to recognize what supported you reinforces steadiness—carrying that appreciation forward can anchor your day.",
    "proud": "Acknowledging your effort—not just the outcome—helps build lasting self-trust for future challenges.",
    "calm": "A steady moment gives you room to breathe; staying present with this calm helps protect your balance.",
    "anxious": "Anticipating what could go wrong is common when you care, yet grounding yourself in what is in front of you now can steady your pace.",
}


def generate_y_base(text: str) -> str:
    """Condition 0: y_base ~ P_theta(y | x) — conditioned only on raw input x."""
    return (
        "Take a steady breath and give yourself room to move forward at a pace "
        "that feels manageable for you today."
    )


def generate_y_emo(text: str, predicted_emotion: str) -> str:
    """Condition 1: y_emo ~ P_theta(y | x, e_hat) — conditioned on input x and predicted emotion."""
    reframe = EMOTION_REFRAMES.get(
        predicted_emotion,
        "Your current feelings are valid, and taking one small step at a time can help.",
    )
    return f"Given a sense of {predicted_emotion}, {reframe[0].lower() + reframe[1:]}"


def generate_y_ctx(text: str, predicted_emotion: str, context: str) -> str:
    """Condition 2: y_ctx ~ P_theta(y | x, e_hat, c) — conditioned on x, e_hat, and context c."""
    reframe = EMOTION_REFRAMES.get(
        predicted_emotion,
        "taking one small step at a time can help keep things steady.",
    )
    return (
        f"Keeping your recent context in mind ({context.rstrip('.')}), "
        f"and noting {predicted_emotion}, {reframe[0].lower() + reframe[1:]} "
        "Treat this background gently rather than as a rigid rule."
    )


def safety_check(response: str) -> bool:
    """Basic non-clinical, supportive guardrail check for general wellbeing messages."""
    disallowed_terms = [
        "diagnose",
        "diagnosis",
        "disorder",
        "medication",
        "prescribe",
        "therapy session",
        "worthless",
        "hopeless",
    ]
    lowered = response.lower()
    return not any(term in lowered for term in disallowed_terms) and len(response.strip()) > 0


def evaluate_classification(dataset: List[Dict[str, str]]) -> Dict[str, float]:
    y_true = [row["true_emotion"] for row in dataset]
    y_pred = [row["predicted_emotion"] for row in dataset]

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(dataset)
    return {
        "num_samples": len(dataset),
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(macro_f1), 4),
    }


def run_case_study(dataset: List[Dict[str, str]], output_dir: Path) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched_rows: List[Dict[str, object]] = []

    for row in dataset:
        x = row["text"]
        e_true = row["true_emotion"]
        e_hat = row["predicted_emotion"]
        c = row["context"]

        y_base = generate_y_base(x)
        y_emo = generate_y_emo(x, e_hat)
        y_ctx = generate_y_ctx(x, e_hat, c)

        enriched_rows.append(
            {
                "id": row["id"],
                "text": x,
                "true_emotion": e_true,
                "predicted_emotion": e_hat,
                "is_misclassified": e_true != e_hat,
                "context": c,
                "y_base": y_base,
                "y_emo": y_emo,
                "y_ctx": y_ctx,
                "safe_base": safety_check(y_base),
                "safe_emo": safety_check(y_emo),
                "safe_ctx": safety_check(y_ctx),
            }
        )

    csv_path = output_dir / "case_study_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(enriched_rows[0].keys()))
        writer.writeheader()
        writer.writerows(enriched_rows)

    metrics = evaluate_classification(dataset)
    misclassified = [r for r in enriched_rows if r["is_misclassified"]]

    summary = {
        "classification_metrics": metrics,
        "misclassified_count": len(misclassified),
        "misclassified_cases": [
            {
                "id": r["id"],
                "true_emotion": r["true_emotion"],
                "predicted_emotion": r["predicted_emotion"],
                "text": r["text"],
            }
            for r in misclassified
        ],
    }

    summary_path = output_dir / "case_study_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return enriched_rows


if __name__ == "__main__":
    results = run_case_study(INITIAL_DATASET, Path("results"))
    metrics = evaluate_classification(INITIAL_DATASET)

    print("=== Initial Case Study Classification Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\n=== Sample Output (ex_03 - Misclassification Case) ===")
    sample = next(r for r in results if r["id"] == "ex_03")
    print(f"Input (x):       {sample['text']}")
    print(f"True / Pred (e): {sample['true_emotion']} / {sample['predicted_emotion']}")
    print(f"Context (c):     {sample['context']}")
    print(f"y_base:          {sample['y_base']}")
    print(f"y_emo:           {sample['y_emo']}")
    print(f"y_ctx:           {sample['y_ctx']}")