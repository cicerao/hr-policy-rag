"""python -m hr_rag "How many vacation days carry over?" --role employee"""
import argparse
import os

from .answer import answer

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--role", default="employee")
args = parser.parse_args()
client = None
if os.environ.get("ANTHROPIC_API_KEY"):
    import anthropic
    client = anthropic.Anthropic()
result = answer(args.question, args.role, client)
print(result.text)
if result.sources:
    print("\nRetrieved:", ", ".join(result.sources))
