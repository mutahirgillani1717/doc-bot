import ollama
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("info.txt", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

line_vectors = model.encode(lines)
history = []
last_question = ""
greetings = ["hi", "hello", "salam", "how are you", "okay", "ok", "thanks"]

while True:
    question = input("\nAsk (or type exit): ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue
    if question.lower().strip(" ?!.") in greetings:
        print("Hello! Ask me about Software Tech's services and courses.")
        continue

    search_text = question
    if len(question.split()) <= 3:
        search_text = last_question + " " + question

    scores = util.cos_sim(model.encode(search_text), line_vectors)[0]

    if scores.max().item() < 0.35:
        print("Sorry, I don't know that. Please contact our team.")
        continue

    top = scores.topk(3).indices.tolist()
    facts = "\n".join(lines[i] for i in top)
    rules = (
        "You are the assistant of Software Tech. Answer in 1 or 2 short sentences. "
        "Use only these facts. Do not promise features or prices. For custom requests, "
        "suggest a free consultation.\n" + facts
    )

    messages = [{"role": "system", "content": rules}] + history[-4:]
    messages.append({"role": "user", "content": question})

    reply = ollama.chat(model="llama3.2:3b", messages=messages, options={"temperature": 0})
    answer = reply["message"]["content"]
    print(answer)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    last_question = search_text