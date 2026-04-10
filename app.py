import os
import io
import base64
from flask import Flask, request, jsonify
from PIL import Image
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

app = Flask(__name__)

# --- Configuration for Model Loading ---
# The model will be loaded directly from Hugging Face Hub using the repo_id
HF_REPO_ID = "rakib-rs/donut_receipt_parser" # <<< REPLACE WITH YOUR ACTUAL HF_REPO_ID

processor = None
model = None

def load_model():
    global processor, model
    if model is None or processor is None:
        # Load processor and model from Hugging Face Hub
        processor = DonutProcessor.from_pretrained(HF_REPO_ID)
        # Assuming the merged model is full precision, we load without quantization_config
        model = VisionEncoderDecoderModel.from_pretrained(HF_REPO_ID)

        # Set pad_token_id and decoder_start_token_id
        model.config.decoder_start_token_id = processor.tokenizer.bos_token_id
        model.config.pad_token_id = processor.tokenizer.pad_token_id

        model.eval()
        if torch.cuda.is_available():
            model.to("cuda")

# --- Prediction Function (similar to what you already have) ---
def predict_on_image(image_bytes, max_length=512):
    global processor, model
    if processor is None or model is None:
        load_model()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pixel_values = processor.image_processor(image, return_tensors="pt").pixel_values

    if torch.cuda.is_available():
        pixel_values = pixel_values.to("cuda")

    outputs = model.generate(
        pixel_values=pixel_values,
        decoder_input_ids=torch.tensor([[model.config.decoder_start_token_id]]).to(model.device),
        max_length=max_length,
        early_stopping=True,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
        num_beams=1,
        bad_words_ids=[[processor.tokenizer.unk_token_id]],
        return_dict_in_generate=True,
    )

    generated_text = processor.tokenizer.batch_decode(outputs.sequences)[0]
    return generated_text

# --- API Endpoint ---
@app.route("/predict", methods=["POST"])
def predict():
    if not request.json or 'image' not in request.json:
        return jsonify({"error": "Please send a JSON with an 'image' field (base64 encoded)."}), 400

    try:
        # Decode base64 image
        image_data = base64.b64decode(request.json['image'])
        predicted_text = predict_on_image(image_data)
        return jsonify({"prediction": predicted_text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "message": "Donut OCR API is running!"})

if __name__ == "__main__":
    load_model() # Load model when starting locally
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
