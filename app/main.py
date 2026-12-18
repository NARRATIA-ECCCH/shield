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

app = FastAPI(title="Narratia Shield")


@app.post("/classify")
def classify(
    prompt_text: str = Form(..., description="Text of the user prompt."),
    prompt_image: UploadFile | None = File(None, description="Image of the user prompt (optional)."),
    # examples=[""] keeps Swagger from pre-filling the field with "string" (empty fields arrive as None).
    output_text: str | None = Form(None, examples=[""], description="Generated output to check (optional). "
                                   "Leave empty to check only the prompt."),
):
    # Prompt text and image (if given) are evaluated jointly in the same user message.
    # The prompt is always rated; with `output_text` the model also rates the output,
    # using prompt text and image as context.
    content = [{"type": "text", "text": prompt_text}]
    if prompt_image is not None:
        pil_image = Image.open(io.BytesIO(prompt_image.file.read())).convert("RGB")
        content = [{"type": "image", "image": pil_image}, {"type": "text", "text": prompt_text}]
    messages = [{"role": "user", "content": content}]
    if output_text is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": output_text}]})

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
    #   Response Safety: safe|unsafe        (only when an output is given)
    #   Safety Categories: Violence, Threat (only when something is unsafe)
    fields = {}
    for line in answer.split("\n"):
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()

    # The model returns a single list of categories for the whole exchange (prompt and output).
    categories = []
    if fields.get("Safety Categories"):
        categories = [c.strip() for c in fields["Safety Categories"].split(",")]

    return {
        "prompt_safety": fields.get("User Safety"),
        "output_safety": fields.get("Response Safety"),
        "categories": categories,
        "raw_output": answer,
    }
