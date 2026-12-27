"""Sheet 3 walkthrough status check.

The source walkthrough and its inputs were not present in the provided workspace.
This script records that fact without inventing a replacement walkthrough.
"""
from pathlib import Path


def main():
    message = (
        "Sheet 3 walkthrough was not reproduced: no Sheet 3 source code, sample data, "
        "or instructions were present in the workspace when this project was created.\n"
        "Provide those materials to complete a faithful reproduction.\n"
    )
    output = Path(__file__).with_name("execution_output.txt")
    output.write_text(message, encoding="utf-8")
    print(message, end="")
    print(f"Status saved to {output}")


if __name__ == "__main__":
    main()
