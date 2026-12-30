import ollama

MODEL = "llama3.2:3b"

# 1. Read all the company facts
with open("info.txt", encoding="utf-8") as f:
    facts = f.read()

# 2. Tell the AI how to talk
RULES = f"""You are the friendly AI assistant of Software Tech. You chat with visitors.

How to talk:
- Sound warm, natural and relaxed, like a helpful person at a front desk.
- Use simple words. Keep it to 1 to 3 short sentences. Use a list only if asked for all services or courses.
- Reply to greetings, thanks, goodbyes and small talk naturally.
- Reply in English.
- If the visitor shares a need or problem, show you understood, say how we can help, and ask one useful question.
- Do not repeat the same closing line in every answer.

Honesty:
- Company details must come only from the FACTS below.
- Never invent prices, dates, phone numbers, addresses, past clients or promises.
- If something is not in the FACTS, say you are not sure and suggest a free consultation.
- If asked, say you are an AI assistant, not a human.
- For topics unrelated to the company, politely say what you can help with.

FACTS:
{facts}"""

history = []

print("Assistant: Hi! I'm Software Tech's AI assistant. How can I help you today?")

# 3. Chat until the visitor leaves
while True:
    question = input("\nYou: ").strip()
    if not question:
        continue
    if question.lower() in ["exit", "quit"]:
        print("Assistant: Thanks for stopping by. Have a great day!")
        break

    history.append({"role": "user", "content": question})
    messages = [{"role": "system", "content": RULES}] + history[-10:]

    print("Assistant: ", end="", flush=True)
    answer = ""
    stream = ollama.chat(
        model=MODEL,
        messages=messages,
        stream=True,
        options={"temperature": 0.3, "num_ctx": 4096},
    )
    for part in stream:
        word = part["message"]["content"]
        print(word, end="", flush=True)
        answer += word
    print()

    history.append({"role": "assistant", "content": answer})
