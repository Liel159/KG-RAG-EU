import os
import sys

# Add the project root to sys.path so src/ is importable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_engine import query_index
import logging

if __name__ == "__main__":
    print("Initializing and checking index...")
    test_prompt = (
        "According to Regulation (EC) No 178/2002, what is the legal definition of 'food'? "
        "List what is explicitly excluded from this definition. "
        "Specify all the references and the article where the answer is sourced."
    )
    print(f"Querying: {test_prompt}\n")

    # query_index now returns a QueryResult.
    # str(result) is backward-compatible and prints answer + references.
    result = query_index(test_prompt, mode="hybrid", with_references=True)

    print("\n--- RESPONSE ---")
    print(result.answer)

    if result.references:
        print(result.formatted_references)
    else:
        print("\n(No source references found in the index.)")