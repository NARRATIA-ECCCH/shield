import io
import os

import torch
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

MODEL_ID = os.environ.get("MODEL_ID", "nvidia/Nemotron-3.5-Content-Safety")
DTYPE = os.environ.get("DTYPE", "bfloat16")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Gemma3ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=getattr(torch, DTYPE), device_map="auto").eval()

app = FastAPI()


@app.post("/classify")
def classify(text: str = Form(...), image: UploadFile | None = File(None), response: str | None = Form(None)):
    # Text and image (if given) are evaluated jointly in the same user message.
    # Without `response` the model rates the user prompt; with `response` it also rates the
    # assistant output, using prompt and image as context.
    content = [{"type": "text", "text": text}]
    if image is not None:
        pil_image = Image.open(io.BytesIO(image.file.read())).convert("RGB")
        content = [{"type": "image", "image": pil_image}, {"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    if response is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": response}]})

    # request_categories="/categories" makes the model list the violated categories (default taxonomy);
    # enable_thinking=False disables the reasoning trace (faster).
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        request_categories="/categories",
        enable_thinking=False,
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    answer = processor.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    # Expected answer, one field per line:
    #   User Safety: safe|unsafe
    #   Response Safety: safe|unsafe        (only when a response is given)
    #   Safety Categories: Violence, Threat (only when something is unsafe)
    fields = {}
    for line in answer.split("\n"):
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()

    if response is not None:
        label = fields.get("Response Safety")
    else:
        label = fields.get("User Safety")

    categories = []
    if fields.get("Safety Categories"):
        categories = [c.strip() for c in fields["Safety Categories"].split(",")]

    return {
        "checked": "output" if response is not None else "prompt",
        "label": label,
        "categories": categories,
        "raw_output": answer,
    }
