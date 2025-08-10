import os
import gradio as gr
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.document import DocTagsDocument
import google.generativeai as genai

# Make directories for temporary files
os.makedirs("temp_images", exist_ok=True)

# === HARDCODED GEMINI API KEY ===
GEMINI_API_KEY = "AIzaSyAi82LEq40TBHs8pweJJ43Z1CkolrQD2CI"  # Replace this with your actual key
genai.configure(api_key=GEMINI_API_KEY)

# Initialize SmolDocling model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

processor = None
model = None

def load_models():
    global processor, model
    try:
        processor = AutoProcessor.from_pretrained("ds4sd/SmolDocling-256M-preview")
        model = AutoModelForVision2Seq.from_pretrained(
            "ds4sd/SmolDocling-256M-preview", torch_dtype=dtype
        ).to(DEVICE)
        print("[DEBUG] SmolDocling model loaded successfully", flush=True)
        return True
    except Exception as e:
        print(f"[ERROR] Loading models: {e}", flush=True)
        return False

def process_image_with_model(image):
    global processor, model
    if processor is None or model is None:
        load_models()
        if processor is None or model is None:
            return "Error: Failed to load models"

    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Convert this page to docling."}
                ]
            },
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors="pt", truncation=True, padding=True).to(DEVICE)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=8192)
            prompt_len = inputs.input_ids.shape[1]
            trimmed_ids = generated_ids[:, prompt_len:]
            doctags = processor.batch_decode(trimmed_ids, skip_special_tokens=False)[0].lstrip()

        print("[DEBUG] DocTags extracted from image", flush=True)
        return doctags
    except Exception as e:
        print(f"[ERROR] Processing image: {e}", flush=True)
        return f"Error processing image: {str(e)}"

def extract_text_from_image(image):
    try:
        doctags = process_image_with_model(image)
        doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [image])
        doc = DoclingDocument(name="Image Document")
        doc.load_from_doctags(doctags_doc)
        print("[DEBUG] Markdown extracted", flush=True)
        return doc.export_to_markdown()
    except Exception as e:
        print(f"[ERROR] Extracting text: {e}", flush=True)
        return f"Error extracting text: {str(e)}"

def grade_answer(question_text, reference_answer_text, student_answer_text):
    try:
        prompt = f"""
        You are an expert grader. Your task is to grade a student's answer to a question.

        QUESTION:
        {question_text}

        REFERENCE ANSWER:
        {reference_answer_text}

        STUDENT'S ANSWER:
        {student_answer_text}

        Please evaluate the student's answer based on:
        1. Accuracy of content
        2. Completeness
        3. Critical thinking
        4. Clarity of expression

        Provide detailed feedback on strengths and areas for improvement. 
        Then give a numerical score out of 10.

        FORMAT YOUR RESPONSE AS:

        ## Evaluation
        [Your detailed evaluation here]

        ## Score
        [Score]/10
        """
        response = genai.GenerativeModel('gemini-1.5-pro').generate_content(prompt)
        print("[DEBUG] Grading completed", flush=True)
        return response.text
    except Exception as e:
        print(f"[ERROR] Grading answer: {e}", flush=True)
        return f"Error in grading: {str(e)}"

def process_images_and_grade(question_image, answer_image):
    try:
        if question_image is None or answer_image is None:
            return "Please provide both question and answer images."

        img_q = Image.fromarray(question_image).convert("RGB")
        img_a = Image.fromarray(answer_image).convert("RGB")

        extracted_question = extract_text_from_image(img_q)
        extracted_answer = extract_text_from_image(img_a)

        result = grade_answer(extracted_question, extracted_answer, extracted_answer)
        return result
    except Exception as e:
        print(f"[ERROR] Processing and grading: {e}", flush=True)
        return f"Error in processing: {str(e)}"

# Gradio Interface
def create_interface():
    with gr.Blocks(title="Assignment Grading Tool") as app:
        gr.Markdown("# 📜 Automated Assignment Grading Tool")
        gr.Markdown("Upload question and answer images. Question text is optional.")

        status = gr.Textbox(label="Status", value="Loading models...", interactive=False)

        with gr.Row():
            question_image = gr.Image(label="Question Image", type="numpy", image_mode="RGB")
            answer_image = gr.Image(label="Answer Image", type="numpy", image_mode="RGB")

        grade_button = gr.Button("Grade Answer")
        result = gr.Markdown(label="Grading Result")

        grade_button.click(
            process_images_and_grade,
            inputs=[question_image, answer_image],
            outputs=result
        )

        app.load(lambda: "Models loaded successfully" if load_models() else "Failed to load models", outputs=status)

    return app

# Launch App
if __name__ == "__main__":
    print("[INFO] Starting app...", flush=True)
    interface = create_interface()
    interface.launch(share=True)
