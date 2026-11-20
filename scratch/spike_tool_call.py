"""Throwaway spike: raw tool calling with the Groq SDK (no LangChain)."""
import json
import os
import sys

from dotenv import load_dotenv
from groq import Groq

# Step 0: read the key and model name from .env (never print the key).
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL")
if not api_key or not model:
    sys.exit("Set GROQ_API_KEY and GROQ_MODEL in .env first.")
client = Groq(api_key=api_key)


# Step 1: our fake tool. A normal Python function with hard-coded data.
def get_order_status(order_id: str) -> dict:
    if order_id == "DM-10234":
        return {"order_id": "DM-10234", "status": "DELIVERED", "payment_method": "UPI"}
    return {"error": "order not found"}


# Step 2: describe the tool to the model as a JSON schema.
tools = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Look up the status and payment method of an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "e.g. DM-10234"}},
            "required": ["order_id"],
        },
    },
}]

# Step 3: send the customer's message, plus the tool description.
messages = [{"role": "user", "content": "My order DM-10234 says delivered but I never got it. What is its status?"}]
response = client.chat.completions.create(model=model, messages=messages, tools=tools, tool_choice="auto")
reply = response.choices[0].message

# Step 4: did the model ask to use a tool? If not, just print its answer.
if not reply.tool_calls:
    print("=== MODEL REPLIED WITHOUT A TOOL CALL ===")
    print(reply.content)
    sys.exit()

call = reply.tool_calls[0]
args = json.loads(call.function.arguments)  # arguments arrive as a JSON string
print("=== 1. MODEL TOOL CALL ===")
print("name:", call.function.name)
print("arguments:", args)

# Step 5: run OUR function with the arguments the model chose.
result = get_order_status(**args)
print("\n=== 2. TOOL RESULT ===")
print(result)

# Step 6: send the result back as a tool message and get the final answer.
messages.append(reply)  # the assistant message that contained the tool call
messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
final = client.chat.completions.create(model=model, messages=messages, tools=tools)
print("\n=== 3. FINAL REPLY ===")
print(final.choices[0].message.content)
