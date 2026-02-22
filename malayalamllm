from fastapi import FastAPI, Request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from huggingface_hub import login

# Call this function to log in
login()

app = FastAPI()
model_name = "VishnuPJ/MalayaLLM_7B_Instruct_v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        data = await request.json()
        messages = data.get("messages", [])

        user_message = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), None)

        if not user_message:
            return {"choices": [{"message": {"role": "assistant", "content": "നിങ്ങൾ എങ്ങനെയാണ് എന്നെ സഹായിക്കാൻ ആഗ്രഹിക്കുന്നത്?"}}]}

        prompt = f"നിങ്ങൾ ഒരു മലയാളം സംഭാഷണ സഹായിയാണ്. ഉപയോക്താവ് പറയുന്നത് ശ്രദ്ധിച്ച് മറുപടി നൽകുക. ഉപയോക്താവ്: {user_message}"

        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=150)

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        response_text = generated_text.split("ഉപയോക്താവ്:")[1].strip()

        vapi_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": response_text
                    }
                }
            ]
        }
        return vapi_response

    except Exception as e:
        return {"error": str(e)}, 500