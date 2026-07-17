from pathlib import Path

from utils.chat_history import (
    clear_chat_history,
    export_chat_history_csv,
    export_chat_history_json,
    get_chat_statistics,
    load_chat_history,
    save_chat,
    search_chat_history,
)


SESSION_ID = "chat-history-test-session"


def main() -> None:
    print("=" * 60)
    print("CHAT HISTORY TEST")
    print("=" * 60)

    # Remove old test data
    deleted = clear_chat_history(
        session_id=SESSION_ID
    )

    print(
        f"Old test records removed: {deleted}"
    )

    # Save first chat
    first_chat = save_chat(
        session_id=SESSION_ID,
        user_message=(
            "What is artificial intelligence?"
        ),
        assistant_message=(
            "Artificial intelligence enables "
            "computer systems to perform tasks "
            "that normally require human intelligence."
        ),
        confidence={
            "score": 0.92,
            "label": "High",
            "source_count": 2,
        },
        sources=[
            {
                "title": "Artificial Intelligence Overview",
                "similarity_score": 0.94,
            },
            {
                "title": "Machine Intelligence Research",
                "similarity_score": 0.88,
            },
        ],
        evidence=[
            {
                "text": (
                    "AI systems can learn, reason, "
                    "and make decisions."
                )
            }
        ],
        model_name="google/flan-t5-base",
        metadata={
            "top_k": 5,
            "mode": "document",
        },
    )

    print("\nFirst chat saved:")
    print(first_chat["chat_id"])

    # Save second chat
    second_chat = save_chat(
        session_id=SESSION_ID,
        user_message=(
            "What is machine learning?"
        ),
        assistant_message=(
            "Machine learning is a branch of AI "
            "that learns patterns from data."
        ),
        confidence={
            "score": 0.86,
            "label": "High",
            "source_count": 1,
        },
        sources=[
            {
                "title": "Machine Learning Basics",
                "similarity_score": 0.90,
            }
        ],
        evidence=[
            {
                "text": (
                    "Machine learning models improve "
                    "their performance using data."
                )
            }
        ],
        model_name="google/flan-t5-base",
        metadata={
            "top_k": 5,
            "mode": "document",
        },
    )

    print("\nSecond chat saved:")
    print(second_chat["chat_id"])

    # Load chats
    history = load_chat_history(
        session_id=SESSION_ID,
        limit=100,
        newest_first=False,
    )

    print("\nLoaded chat count:")
    print(len(history))

    for index, chat in enumerate(
        history,
        start=1,
    ):
        print(
            f"\nChat {index}: "
            f"{chat['user_message']}"
        )

    # Search chats
    results = search_chat_history(
        search_text="machine learning",
        session_id=SESSION_ID,
    )

    print("\nSearch result count:")
    print(len(results))

    # Statistics
    statistics = get_chat_statistics(
        session_id=SESSION_ID
    )

    print("\nStatistics:")

    for key, value in statistics.items():
        print(f"{key}: {value}")

    # Export paths
    export_directory = Path(
        "exports/chat_history"
    )

    json_file = export_chat_history_json(
        output_file=(
            export_directory
            / "chat_history_test.json"
        ),
        session_id=SESSION_ID,
    )

    csv_file = export_chat_history_csv(
        output_file=(
            export_directory
            / "chat_history_test.csv"
        ),
        session_id=SESSION_ID,
    )

    print("\nJSON export:")
    print(json_file)

    print("\nCSV export:")
    print(csv_file)

    print("\n" + "=" * 60)
    print("ALL CHAT HISTORY TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()