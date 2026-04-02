# AI Resume Analyzer

An intelligent resume analysis tool powered by Google Gemini AI and RAG (Retrieval Augmented Generation). Upload your resume and get targeted feedback, improvement suggestions, and a professional rating—all in one clean, centered interface.

## Live Demo

**Try it now:** [https://ai-resume-analyzer-diwanshu-gg.streamlit.app/](https://ai-resume-analyzer-diwanshu-gg.streamlit.app/)

## Features

- **Resume Upload & Processing**: Upload your PDF resume and extract text automatically
- **AI-Powered Q&A**: Ask targeted questions about your resume content
- **Improvement Suggestions**: Get actionable recommendations to strengthen your resume
- **Resume Rating**: Receive a professional rating (out of 10) with strengths and areas to improve
- **Centered Layout**: Clean, responsive design with proper spacing and section organization
- **Fallback Logic**: Seamless degradation if AI models are unavailable—heuristic answers keep the app functional
- **Model Discovery**: Automatically discovers and selects the best available Google Gemini models
- **Developer Link**: Quick access to the developer's LinkedIn profile

## Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) - Simple Python web framework
- **PDF Processing**: [PyPDF2](https://github.com/py-pdf/PyPDF2) - Extract text from PDFs
- **RAG Pipeline**: 
  - [LangChain](https://python.langchain.com/) - Framework for building AI applications
  - [LangChain Community](https://python.langchain.com/) - Community integrations
  - [FAISS](https://github.com/facebookresearch/faiss) - Vector database for semantic search
- **AI Models**: 
  - [Google Generative AI](https://ai.google.dev/) - Gemini embeddings and chat models
  - [google-genai](https://github.com/googleapis/python-genai) - Google AI SDK

## Project Structure

```
ai-resume-analyzer/
├── app.py              # Main Streamlit application with UI
├── rag_pipeline.py     # RAG pipeline with LLM and embedding logic
├── utils.py            # PDF text extraction utilities
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore file
└── README.md           # This file
```

## Local Setup

### Prerequisites

- Python 3.8+
- pip or uv package manager
- Google API Key (for Gemini models)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ai-resume-analyzer
   ```

2. **Create a virtual environment** (optional but recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   
   To get a Google API Key:
   - Visit [Google AI Studio](https://aistudio.google.com/app/apikeys)
   - Create a new API key
   - Copy and paste it into your `.env` file

5. **Run the app locally**
   ```bash
   streamlit run app.py
   ```
   
   The app will open at `http://localhost:8501`

## Deploying to Streamlit Cloud

### Steps

1. **Push to GitHub**
   ```bash
   git add .
   git commit -m "Initial commit"
   git push origin main
   ```

2. **Connect to Streamlit Cloud**
   - Go to [Streamlit Cloud](https://streamlit.io/cloud)
   - Click "New app"
   - Select your GitHub repository
   - Choose the branch (e.g., `main`)
   - Set the main file path to `app.py`

3. **Add Secrets**
   - In Streamlit Cloud, go to **App settings** → **Secrets**
   - Add your Google API Key:
     ```toml
     google_api_key = "your_google_api_key_here"
     linkedin_url = "https://www.linkedin.com/in/your-profile/"
     ```

4. **Deploy**
   - Click "Deploy"
   - Your app will be live in a few moments!

## How It Works

### 1. Resume Upload
- Users upload a PDF resume
- Text is extracted using PyPDF2

### 2. RAG Pipeline Initialization
- Text is split into chunks (500 characters with 50-character overlap)
- Chunks are converted to vector embeddings using Google Generative AI
- Vectors are stored in FAISS for semantic search

### 3. Query Processing
- User questions are embedded using the same model
- FAISS retrieves the most relevant resume chunks
- Retrieved context is sent to Google Gemini along with the user's query
- The LLM generates a contextual, personalized answer

### 4. Fallback Mechanisms
If AI models are unavailable:
- **Embedding fallback**: Keyword-based retrieval (no semantic embeddings)
- **LLM fallback**: Heuristic answers based on resume content
- **Model discovery**: Automatically tries multiple Gemini model versions

## Usage Guide

### Step 1: Upload Resume
- Click the "Upload Resume" button
- Select a PDF file from your computer

### Step 2: Ask Questions
Once your resume is processed, you can:
- Type any question about your resume (e.g., "What technologies do I know?" or "What are my main achievements?")
- Press Enter or click outside to submit

### Step 3: Get Suggestions
- Click **"Give Improvement Suggestions"** to receive actionable recommendations to strengthen your resume

### Step 4: Rate Your Resume
- Click **"Rate Resume"** to get a professional rating (out of 10) with feedback on strengths and gaps

### Step 5: Connect
- Click **"Connect with Dev."** to visit the developer's LinkedIn profile

## Configuration

### Adjusting RAG Parameters

In `rag_pipeline.py`, you can customize:

```python
# Text chunking
chunk_size=500          # Characters per chunk
chunk_overlap=50        # Overlap between chunks

# Model preferences
preferred_prefixes=[
    "gemini-2.0-flash",   # Try this first
    "gemini-1.5-flash",   # Then this
    "gemini-1.5-pro"      # Then this
]
```

### Customizing Heuristic Answers

Edit the `role_keywords` dictionary in `rag_pipeline.py` to add more job profiles or customize keywords.

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | >=1.34 | Web app framework |
| PyPDF2 | >=3.0.1 | PDF text extraction |
| langchain-community | >=0.3.0 | RAG integrations |
| langchain-text-splitters | >=0.3.0 | Text chunking |
| langchain-google-genai | >=2.0.0 | Google AI integration |
| google-genai | >=1.0.0 | Google AI SDK |
| faiss-cpu | >=1.8.0 | Vector database (CPU) |

## Troubleshooting

### "Failed to initialize resume analyzer"
- **Cause**: API key not set or network issue
- **Solution**: Check `GOOGLE_API_KEY` in `.env` or Streamlit Secrets

### "Gemini model was unavailable"
- **Expected**: App falls back to heuristic answers based on your resume
- **Solution**: No action needed; the app continues to work

### "No text chunks were created"
- **Cause**: PDF is empty or corrupted
- **Solution**: Upload a valid PDF with readable text

### FAISS import errors on Streamlit Cloud
- **Solution**: The `faiss-cpu` package is included in `requirements.txt`; just redeploy

## Contributing

Improvements and bug reports are welcome! Feel free to:
- Open issues
- Submit pull requests
- Suggest features

## Contact

**Developer**: Diwanshu Gangwar  
**LinkedIn**: [https://www.linkedin.com/in/diwanshu-gangwar](https://www.linkedin.com/in/diwanshu-gangwar)

## License

This project is open source and available under the MIT License.

---

**Ready to analyze your resume?** Visit the [live demo](https://ai-resume-analyzer-diwanshu-gg.streamlit.app/) now!
