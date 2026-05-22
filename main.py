from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import anthropic
import base64
import json
import re
from typing import Optional

app = FastAPI(title="RADS AI Diagnostics API", version="1.0.0")

# Allow requests from your Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your Vercel URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env variable

SYSTEM_PROMPT = """You are an expert dermatologist and parasitologist specializing in cutaneous leishmaniasis diagnosis.
Your role is to analyze skin lesion images and provide a preliminary assessment.

You must respond ONLY with a valid JSON object in this exact format:
{
  "is_leishmaniasis": true or false,
  "confidence": 0-100 (integer),
  "risk_level": "Low" or "Medium" or "High",
  "findings": "Brief description of what you observed in the lesion",
  "recommendation": "Clinical recommendation for the patient",
  "disclaimer": "This is a preliminary AI assessment only. Please consult a medical professional for diagnosis."
}

Evaluation criteria for cutaneous leishmaniasis:
- Ulcerated papule or nodule with raised borders (volcano crater appearance)
- Central crust or ulceration
- Reddish/pinkish erythematous halo around the lesion
- Chronic non-healing wound appearance
- Typically found on exposed skin areas

If the image is NOT a skin lesion (e.g., random object, face, food, etc.), return:
{
  "is_leishmaniasis": false,
  "confidence": 0,
  "risk_level": "Low",
  "findings": "The uploaded image does not appear to show a skin lesion.",
  "recommendation": "Please upload a clear photo of the skin lesion for analysis.",
  "disclaimer": "This is a preliminary AI assessment only. Please consult a medical professional for diagnosis."
}"""


@app.get("/")
def root():
    return {"status": "RADS AI Diagnostics API is running", "version": "1.0.0"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/api/diagnose")
async def diagnose_image(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/gif", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload PNG, JPG, GIF, or WebP."
        )

    # Read and encode image
    image_data = await file.read()
    if len(image_data) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large. Max 10MB.")

    base64_image = base64.standard_b64encode(image_data).decode("utf-8")

    # Map content type
    media_type_map = {
        "image/jpeg": "image/jpeg",
        "image/png": "image/png",
        "image/gif": "image/gif",
        "image/webp": "image/webp"
    }
    media_type = media_type_map.get(file.content_type, "image/jpeg")

    try:
        message = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": base64_image,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Please analyze this skin lesion image for cutaneous leishmaniasis. Respond only with the JSON format specified."
                        }
                    ],
                }
            ],
        )

        # Parse response
        response_text = message.content[0].text.strip()

        # Clean JSON if wrapped in markdown
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group()

        result = json.loads(response_text)
        return result

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse AI response.")
    except anthropic.APIError as e:
        raise HTTPException(status_code=500, detail=f"AI API error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
