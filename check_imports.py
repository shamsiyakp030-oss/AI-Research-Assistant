import sys
import os

print("Python:", sys.executable)
print("Current Directory:", os.getcwd())

# Test answer_generation
try:
    from utils.answer_generation import generate_answer
    print("✅ answer_generation imported successfully")
except Exception as e:
    print("❌ answer_generation:", e)

# Test semantic_search
try:
    from utils.semantic_search import semantic_search
    print("✅ semantic_search imported successfully")
except Exception as e:
    print("❌ semantic_search:", e)

print("\nImport test completed.")
