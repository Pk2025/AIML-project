Automated Assignment Grading Tool

An AI-powered web application that automatically extracts text from question and answer images, then grades the student's answer based on the question using advanced language models.

 Features

-Image-based Input: Upload images of questions and student answers.
- Optical Character Recognition (OCR):Uses a vision-to-text model (SmolDocling) to extract text from            images.
- Automated Grading: Grades answers by comparing extracted text to the question and reference answers using Google’s Gemini API.
- Detailed Feedback: Provides detailed evaluation and a numerical score.
- Interactive Web Interface: Built with Gradio for easy use via a web browser.


 Technologies Used

- Python 3.8+
- PyTorch
- Hugging Face Transformers (`ds4sd/SmolDocling-256M-preview`)
- Google Generative AI (Gemini API)
- Gradio (for the web UI)
- Pillow (image processing)
- docling-core (document processing)






Setup and Installation

1. Clone the repository

git clone https://github.com/yourusername/assignment-grading-tool.git
cd assignment-grading-tool

2. Create and activate a virtual environment
python -m venv venv
# Windows

3. Install required packages
pip install -r requirements.txt

4. Set your Gemini API Key
GEMINI_API_KEY = "YOUR_ACTUAL_API_KEY"

5. Run the app
python grading_app.py

Usage
•	Open the local URL printed by Gradio (usually http://localhost:7860).
•	Upload the Question Image and Answer Image.
•	Click Grade Answer.
•	The app will display detailed grading feedback and a score out of 10.





Project Structure
grading_app.py          
requirements.txt       
temp_images/           
README.md              

Notes
•	The grading is powered by Google’s Gemini model via the google-generativeai library. Make sure your API key is valid and has proper access.
•	The SmolDocling model requires a GPU-enabled device for best performance but also works on CPU.
•	For better security, avoid hardcoding API keys in the source code.

Future Work
•	Add support for multi-page documents.
•	Integrate more robust OCR models.
•	Add user authentication and history tracking.
•	Support more flexible grading criteria.

