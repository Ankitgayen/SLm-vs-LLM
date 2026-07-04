import re

def extract_ground_truth(answer_text):
    """
    Extract final answer from GSM8K answer format.

    Example:
    #### 18

    Returns:
    18
    """

    match = re.search(r"####\s*(-?\d+)", answer_text)

    if match:
        return match.group(1)

    return None

def extract_number(text):
    """
    Extract first numeric answer from model output.
    """

    match = re.search(r"-?\d+\.?\d*", str(text))

    if match:
        return match.group()

    return None

import re

def extract_last_number(text):

    numbers = re.findall(
        r"-?\d+\.?\d*",
        str(text)
    )

    if numbers:
        return numbers[-1]

    return None


def extract_final_answer(text):
    """
    Extract the answer after FINAL_ANSWER:
    """

    match = re.search(
        r"FINAL_ANSWER:\s*(-?\d+\.?\d*)",
        str(text),
        re.IGNORECASE
    )

    if match:
        return match.group(1)

    # Fallback: last number if FINAL_ANSWER isn't found
    numbers = re.findall(
        r"-?\d+\.?\d*",
        str(text)
    )

    if numbers:
        return numbers[-1]

    return None