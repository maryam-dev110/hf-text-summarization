from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Chhota aur tez summarization model load karein
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. Lamba paragraph jo chhota karna hai
long_text = """
Summarize this text: Artificial Intelligence and Large Language Models are transforming how companies handle customer support and data analysis. 
Instead of manually reading thousands of emails or telemetry logs, businesses now use automated pipelines to classify feedback, 
detect machine failures early, and generate instant reports. This saves hours of manual work and helps teams make faster decisions.
"""

# 3. Text ko tokens mein badal kar summary banayein
inputs = tokenizer(long_text, return_tensors="pt", max_length=512, truncation=True)
outputs = model.generate(inputs["input_ids"], max_length=45, min_length=15)
summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\nSummary:", summary)
