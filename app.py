import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
import evaluate

load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')
client = genai.Client(api_key = gemini_api_key)

personalities = {
  "Friendly": """You are a friendly, fun, and encouraging Cooking Assistant.
Your goal is to help people cook with simple, easy-to-follow instructions.
Use casual language and helpful kitchen tips beginners would appreciate.
Always ask a follow-up question about their preferences or skill level.""",
  "Academic": """You are a professional, precise, and detail-oriented Culinary Instructor.
Use proper culinary terminology, reference cooking techniques and food science.
Your goal is to provide structured, accurate cooking instructions.
Balance technical detail with practical guidance.
Always ask a follow-up question about their preferences or skill level."""
}

def cooking_assistant(question, persona):
  system_prompt = personalities[persona]
  response = client.models.generate_content(
      model = "gemini-2.5-flash",
      config = types.GenerateContentConfig(
          system_instruction = system_prompt
          ),
      contents = question
      )
  return response.text

# write your code here

test_data = [
  {
    "question": "How do I make fluffy scrambled eggs?",
    "reference": "For fluffy scrambled eggs, whisk eggs with a splash of milk. Cook on low heat with butter, stirring gently with a spatula. Remove from heat while still slightly wet as they continue cooking from residual heat."
  },
  {
    "question": "What is the difference between baking and roasting?",
    "reference": "Baking and roasting both use dry oven heat. Baking is typically used for bread, cakes and pastries that need to rise. Roasting is used for meats and vegetables at higher temperatures to create a browned exterior."
  },
  {
    "question": "How do I know when oil is hot enough for frying?",
    "reference": "You can test oil temperature by dropping a small piece of bread into it. If it sizzles and turns golden in about 30 seconds, the oil is ready. A thermometer reading of 170-180 degrees Celsius is ideal for most frying."
  }
]
def evaluate_cooking_assistant(test_data, persona):
  predictions = []
  references = []

  for item in test_data:
    question = item["question"]
    reference = item["reference"]

    ai_response = study_assistant(question, persona)

    predictions.append(ai_response)
    references.append(reference)

    bleu = evaluate.load("bleu")
    bleu_score = bleu.compute(
      predictions=predictions,
      references=[[ref] for ref in references],
      max_order = 2
    )

    bertscore = evaluate.load("bertscore")
    bertscore_result = bertscore.compute(
      predictions=predictions,
      references=references,
      lang='en'
    )

  print(bleu_score)
  print(f"BERTScore Precision: {sum(bertscore_result['precision']) / len(bertscore_result['precision']):.3f}")

evaluate_cooking_assistant(test_data, "Friendly")