from utils.response_formatter import (
    create_download_data,
    format_rag_response,
    response_to_json,
    response_to_markdown,
    response_to_text,
)


sample_result = {
    "success": True,
    "question": "What is reinforcement learning?",
    "answer": (
        "Reinforcement learning is a machine learning approach "
        "where an agent learns by interacting with an environment "
        "and receiving rewards or penalties."
    ),
    "confidence": {
        "score": 0.78,
        "percentage": 78.0,
        "label": "High",
        "average_similarity": 0.72,
        "highest_similarity": 0.81,
        "lowest_similarity": 0.65,
        "score_spread": 0.16,
        "source_count": 2,
    },
    "sources": [
        {
            "rank": 1,
            "paper_id": "1234.5678",
            "title": "Introduction to Reinforcement Learning",
            "authors": [
                "Author One",
                "Author Two",
            ],
            "primary_category": "cs.LG",
            "similarity_score": 0.81,
            "chunk_text": (
                "Reinforcement learning allows an agent to learn "
                "through rewards received from an environment."
            ),
        },
        {
            "rank": 2,
            "paper_id": "9876.5432",
            "title": "Deep Reinforcement Learning",
            "authors": "Research Author",
            "primary_category": "cs.AI",
            "similarity_score": 0.72,
            "chunk_text": (
                "Deep reinforcement learning combines neural "
                "networks with reinforcement-learning methods."
            ),
        },
    ],
    "evidence": [
        {
            "rank": 1,
            "paper_id": "1234.5678",
            "title": "Introduction to Reinforcement Learning",
            "similarity_score": 0.81,
            "text": (
                "An agent learns by receiving rewards after "
                "performing actions in an environment."
            ),
        }
    ],
    "model_name": "google/flan-t5-base",
    "timing": {
        "retrieval_seconds": 0.42,
        "generation_seconds": 3.18,
        "total_seconds": 3.60,
    },
    "error": None,
}


formatted = format_rag_response(sample_result)

print("\nFORMATTED RESPONSE")
print(formatted)

print("\nMARKDOWN RESPONSE")
print(response_to_markdown(sample_result))

print("\nTEXT RESPONSE")
print(response_to_text(sample_result))

print("\nJSON RESPONSE")
print(response_to_json(sample_result))

print("\nDOWNLOAD DATA")
print(create_download_data(sample_result))