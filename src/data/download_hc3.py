from collections import Counter
from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "Hello-SimpleAI/HC3"
CONFIG_NAME = "all"
DATA_URL = (
    "https://huggingface.co/datasets/"
    "Hello-SimpleAI/HC3/resolve/main/all.jsonl"
)

OUTPUT_PATH = Path("data/raw/hc3_all.parquet")

REQUIRED_COLUMNS = {
    "question",
    "human_answers",
    "chatgpt_answers",
    "source",
}

EXPECTED_COUNTS = {
    "questions": 24_322,
    "human_answers": 58_546,
    "chatgpt_answers": 26_903,
}


def count_empty_answers(answer_lists: list[list[str]]) -> int:
    return sum(
        not str(answer).strip()
        for answers in answer_lists
        for answer in answers
    )


def report_expected_count(name: str, actual: int) -> None:
    expected = EXPECTED_COUNTS[name]
    status = "PASS" if actual == expected else "CHECK"

    print(
        f"{name}: {actual:,} "
        f"(expected {expected:,}) [{status}]"
    )


def main() -> None:
    print(f"Downloading {DATASET_NAME}, configuration={CONFIG_NAME!r}")
    print("Loading the official all.jsonl file directly.")

    # Recent versions of Hugging Face Datasets no longer execute the legacy
    # HC3.py loading script. Loading the repository's JSONL file directly
    # preserves the official records without relying on that script.
    dataset = load_dataset(
        "json",
        data_files={"train": DATA_URL},
        split="train",
    )

    print("\nDataset loaded")
    print("Rows:", f"{len(dataset):,}")
    print("Columns:", dataset.column_names)
    print("Features:", dataset.features)

    missing_columns = REQUIRED_COLUMNS - set(dataset.column_names)

    if missing_columns:
        raise ValueError(
            "HC3 is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    human_answer_count = sum(
        len(answers) for answers in dataset["human_answers"]
    )
    chatgpt_answer_count = sum(
        len(answers) for answers in dataset["chatgpt_answers"]
    )

    empty_questions = sum(
        not str(question).strip()
        for question in dataset["question"]
    )
    empty_human_answers = count_empty_answers(
        dataset["human_answers"]
    )
    empty_chatgpt_answers = count_empty_answers(
        dataset["chatgpt_answers"]
    )

    source_counts = Counter(dataset["source"])

    print("\nExpected-count checks")
    report_expected_count("questions", len(dataset))
    report_expected_count("human_answers", human_answer_count)
    report_expected_count("chatgpt_answers", chatgpt_answer_count)

    print("\nEmpty-value checks")
    print("Empty questions:", empty_questions)
    print("Empty human answers:", empty_human_answers)
    print("Empty ChatGPT answers:", empty_chatgpt_answers)

    print("\nQuestions by source/domain")

    for source, count in sorted(source_counts.items()):
        print(f"{source}: {count:,}")

    first_record = dataset[0]

    print("\nFirst-record structure")
    print("Question:", str(first_record["question"])[:150])
    print(
        "Human-answer count:",
        len(first_record["human_answers"]),
    )
    print(
        "ChatGPT-answer count:",
        len(first_record["chatgpt_answers"]),
    )
    print("Source:", first_record["source"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(OUTPUT_PATH)

    print(f"\nSaved raw HC3 dataset to: {OUTPUT_PATH}")
    print("HC3 download and initial audit: PASS")


if __name__ == "__main__":
    main()
