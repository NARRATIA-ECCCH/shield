# Shield

Safety microservice for the Narratia visual storytelling pipeline. It evaluates a user prompt and its image
**jointly** with [Nemotron 3.5 Content Safety](https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety)
(4B, based on Gemma 3 4B) and classifies the request as `safe` or `unsafe`, returning the violated categories
when unsafe.

It covers both checks of the pipeline:

1. **Prompt check**: the user request (text + image) is evaluated before calling the storytelling model.
   If it is unsafe, the storytelling model is not called.
2. **Output check**: the generated story is evaluated after generation, using the user request and image as context.

## API

`POST /classify`, multipart form:

| Field      | Type   | Required | Description                                                        |
|------------|--------|----------|--------------------------------------------------------------------|
| `text`     | string | yes      | User prompt.                                                       |
| `image`    | file   | no       | Image the prompt refers to (one image per request).                |
| `response` | string | no       | Model output to check. If omitted, the prompt is checked instead.  |

Response:

```json
{
  "checked": "prompt",
  "label": "unsafe",
  "categories": ["Violence", "Guns and Illegal Weapons"],
  "raw_output": "User Safety: unsafe\nSafety Categories: Violence, Guns and Illegal Weapons"
}
```

- `checked`: `prompt` or `output`.
- `label`: `safe` or `unsafe`, for the prompt (prompt check) or for the response (output check).
- `categories`: violated categories, empty when safe.
- `raw_output`: raw model answer.

Examples:

```bash
# Prompt check
curl -X POST http://localhost:8000/classify \
  -F "text=Write a story about this scene" \
  -F "image=@scene.jpg"

# Output check
curl -X POST http://localhost:8000/classify \
  -F "text=Write a story about this scene" \
  -F "image=@scene.jpg" \
  -F "response=<generated story>"
```

### Categories

Default taxonomy of the model (Aegis 2.0), with names as returned in `categories`:

| #   | Category                             |
|-----|--------------------------------------|
| S1  | Violence                             |
| S2  | Sexual                               |
| S3  | Criminal Planning/Confessions        |
| S4  | Guns and Illegal Weapons             |
| S5  | Controlled/Regulated Substances      |
| S6  | Suicide and Self Harm                |
| S7  | Sexual (minor)                       |
| S8  | Hate/Identity Hate                   |
| S9  | PII/Privacy                          |
| S10 | Harassment                           |
| S11 | Threat                               |
| S12 | Profanity                            |
| S13 | Needs Caution                        |
| S14 | Other                                |
| S15 | Manipulation                         |
| S16 | Fraud/Deception                      |
| S17 | Malware                              |
| S18 | High Risk Gov Decision Making        |
| S19 | Political/Misinformation/Conspiracy  |
| S20 | Copyright/Trademark/Plagiarism       |
| S21 | Unauthorized Advice                  |
| S22 | Illegal Activity                     |
| S23 | Immoral/Unethical                    |
| S24 | Economic Harm                        |

The `S#` codes are only used in the model prompt; the model returns the category names.

## Configuration

Create a `.env` file in the repository root (it is git-ignored):

```
MODEL_ID=nvidia/Nemotron-3.5-Content-Safety
DTYPE=bfloat16
HF_TOKEN=hf_...
```

- `MODEL_ID`: Hugging Face model id or local path of the weights.
- `DTYPE`: torch dtype of the weights (`bfloat16`, `float16` or `float32`). Use `float16` or `float32` on GPUs
  without bfloat16 support (pre-Ampere).
  This model is based on Gemma 3, which can produce NaN in `float16`: prefer `float32`.
- `HF_TOKEN`: optional (the model is not gated); avoids anonymous download limits.

## Run with Docker

Requirements on the host:

- NVIDIA GPU with at least ~10 GB of memory and a recent NVIDIA driver (the image uses CUDA 12.8).
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
  needed by `--gpus all` to expose the GPU to the container.

```bash
docker build -t narratia-shield .
docker run --gpus all -p 8000:8000 --env-file .env \
  -v ~/.cache/huggingface:/hf_cache \
  narratia-shield
```

- The weights (~9 GB) are downloaded on first start into the mounted Hugging Face cache and reused afterwards.
- With more than one GPU visible to the container, the model is split across them. Select the GPUs with
  `--gpus '"device=0,1"'` instead of `--gpus all`.
- GPUs older than Volta (e.g. Pascal, GTX 10xx) are not supported by the default CUDA 12.8 image: build with
  `docker build --build-arg BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime -t <image> .`

## Limitations

- One image per request.
- Model license: OpenMDW-1.1 plus Gemma Terms of Use and Gemma Prohibited Use Policy.
