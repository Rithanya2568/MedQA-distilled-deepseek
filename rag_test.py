from ragas.metrics import faithfulness, answer_relevancy
from ragas.evaluation import evaluate
from datasets import Dataset

# Example test set
data = {
    "question": ["What is the main cause of psoriasis?"],
    "answer": ["Silvery plaques on extensor surfaces"],
    "contexts": [["Psoriasis is characterized by silvery plaques on extensor surfaces."]],
}
dataset = Dataset.from_dict(data)

results = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
print(results)
