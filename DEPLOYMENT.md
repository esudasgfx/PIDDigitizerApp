# Streamlit Cloud Deployment Guide

## Prerequisites

1. **Gemini API Setup**:
   - Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/app/apikey)
   - Keep the API key private and do not commit it to the repository

2. **GitHub Repository**:
   - Push your code to GitHub
   - Ensure `app.py` is in the root directory
   - Include `requirements.txt` in root directory

## Deployment Steps

### 1. Prepare Gemini API Authentication

**Option A: Streamlit Secrets (Recommended for Streamlit Cloud)**
1. Go to [Google AI Studio API keys](https://aistudio.google.com/app/apikey)
2. Create or copy your Gemini API key
3. In Streamlit Cloud dashboard, go to your app → Settings → Secrets
4. Add your API key and model configuration as shown below

**Option B: Environment Variables**
Set these in Streamlit Cloud dashboard:
- `GEMINI_API_KEY`: Your Google AI Studio Gemini API key
- `GEMINI_MODEL_ID`: gemini-2.5-pro

### 2. Deploy to Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click "New app"
4. Configure:
   - **Repository**: Your GitHub repo
   - **Branch**: main (or your preferred branch)
   - **Main file path**: app.py
5. Click "Deploy"

### 3. Configure Secrets (After Initial Deployment)

1. Go to your app dashboard
2. Click "Settings" → "Secrets"
3. Add your Gemini API configuration:

```toml
[gemini]
api_key = "your-actual-api-key"
model_id = "gemini-2.5-pro"
```

## Troubleshooting

- **Authentication Errors**: Ensure `GEMINI_API_KEY` or `[gemini].api_key` is set correctly
- **Import Errors**: Check that all dependencies are in requirements.txt
- **File Path Issues**: All paths are relative, should work on Streamlit Cloud
- **Memory Issues**: Streamlit Cloud has memory limits for free tier

## Cost Considerations

- Gemini API usage is billed separately from any consumer Gemini subscription
- Streamlit Cloud free tier has usage limits
- Consider implementing caching for repeated analyses
